# -*- coding: utf-8 -*-

import os
import scipy.io as io
import cv2
from . import transform4cv2_fetch4 as mytf_fetch4
from . import transform4cv2_fetch1 as mytf_fetch1
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
import random

from config.config import cfg
from core.libs.logger import set_logger

random.seed(cfg.CUDNN.SEED)

import math
import numpy as np

np.random.seed(cfg.CUDNN.SEED)

logger = set_logger()


def _make_dataset(*dirs):

    if not dirs:
        raise ValueError("没有提供数据目录")

    def build_map(directory, suffix):
        result = {}

        for filename in os.listdir(directory):
            if not filename.endswith(suffix):
                continue

            sid = os.path.splitext(filename)[0]

            if sid in result:
                raise RuntimeError("重复图片ID: " + sid)

            result[sid] = os.path.join(directory, filename)

        return result

    maps = [
        build_map(directory,
                  cfg.DATASET.FORMAT_TRAIN_SET
                  if i == 0 else cfg.DATASET.FORMAT_MASK)
        for i, directory in enumerate(dirs)
    ]

    split_dir = os.path.dirname(
        os.path.normpath(str(dirs[0]))
    )

    if os.path.basename(split_dir).lower() == "train":
        manifest = os.path.join(
            os.path.dirname(split_dir), "train.txt"
        )

        if not os.path.isfile(manifest):
            raise FileNotFoundError(manifest)

        with open(manifest, "r") as f:
            ids = [
                os.path.splitext(
                    os.path.basename(x.strip())
                )[0]
                for x in f if x.strip()
            ]
    else:
        ids = sorted(maps[0].keys())

    if len(ids) != len(set(ids)):
        raise RuntimeError("数据列表存在重复ID")

    expected = set(ids)

    for directory, mapping in zip(dirs, maps):

        missing = expected - set(mapping)
        extra = set(mapping) - expected

        if missing or extra:
            raise RuntimeError(
                "{}: missing={}, extra={}".format(
                    directory, len(missing), len(extra)
                )
            )

    results = [
        [mapping[sid] for sid in ids]
        for mapping in maps
    ]

    if len(results) == 1:
        return results[0]

    return tuple(results)




class MyDataSet(Dataset):
    def __init__(self, dataset_dir, aug_is_need=True, p=None):
        im_dir = os.path.join(dataset_dir, "image")
        scr_dir = os.path.join(dataset_dir, "scribble")
        edge_dir = os.environ["SBANET_BOUNDARY_DIR"]
        grayimg_dir = os.path.join(dataset_dir, "gray")

        mean_std = io.loadmat(cfg.DATASET.MEAN_STD)
        mean = mean_std['mean'][0]
        std = mean_std['std'][0]

        self.train_img_size = cfg.TRAIN.TRAIN_IMG_SIZE

        self.fetch4_transform = mytf_fetch4.Compose(
            mytf_fetch4.Normalize(mean=mean, std=std),
            mytf_fetch4.Resize(self.train_img_size, self.train_img_size),
            mytf_fetch4.RandomHorizontalFlip(),
            mytf_fetch4.ToTensor()
        )

        self.im_list, self.scr_list, self.edge_list, self.grayimg_list = _make_dataset(im_dir, scr_dir, edge_dir,
                                                                                       grayimg_dir)

    def __getitem__(self, index):
        # load image
        im_filepath = self.im_list[index]
        scr_filepath = self.scr_list[index]
        edge_filepath = self.edge_list[index]

        im = cv2.imread(im_filepath).astype(np.float32)[:, :, ::-1]
        scr = cv2.imread(scr_filepath).astype(np.float32)[:, :, ::-1]
        edge = cv2.imread(edge_filepath).astype(np.float32)[:, :, ::-1]
        grayimg = cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32)[:, :, ::-1]

        if im is None or scr is None:
            print(im_filepath)

        im, scr, edge, grayimg = self.fetch4_transform(im, scr, edge, grayimg)

        mask = scr.clone()
        gt = mask.clone()

        mask[mask == 2.0] = 255.0
        mask[mask == 1.0] = 255.0
        mask = mask / 255

        gt[gt == 2.0] = 0.
        gt[gt == 1.0] = 255.0
        gt = gt / 255

        grayimg = grayimg / 255

        return im, mask, gt, edge, grayimg

    def __len__(self):
        return len(self.im_list)


def load_train_data():
    dataset = MyDataSet(dataset_dir=cfg.DATASET.TRAIN_SET, p=cfg.TRAIN.DEFAULT_AUG_P)
    dataloader = DataLoader(dataset=dataset, batch_size=cfg.TRAIN.BATCH_SIZE, shuffle=True,
                            num_workers=cfg.DATALOADER.NUM_WORKERS, drop_last=True, pin_memory=True)
    dt_size = math.floor(len(dataloader.dataset) / cfg.TRAIN.BATCH_SIZE)

    logger.warning('Training set: total {} images in dir: {}'.format(dataset.__len__(), cfg.DATASET.TRAIN_SET))
    return dataloader, dt_size


def load_val_data():
    dataset = MyDataSet(dataset_dir=cfg.DATASET.VAL_SET, aug_is_need=False)
    dataloader = DataLoader(dataset=dataset, batch_size=cfg.TRAIN.BATCH_SIZE, shuffle=True,
                            num_workers=cfg.DATALOADER.NUM_WORKERS, drop_last=True, pin_memory=True)
    dt_size = math.floor(len(dataloader.dataset) / cfg.TRAIN.BATCH_SIZE)
    logger.warning('Validation set: total {} images in dir: {}'.format(dataset.__len__(), cfg.DATASET.VAL_SET))
    return dataloader, dt_size


class MyTestDataSet(Dataset):
    def __init__(self, dataset_dir, test_size=352):
        im_dir = os.path.join(dataset_dir, 'image')

        mean_std = io.loadmat(cfg.DATASET.MEAN_STD)
        mean = mean_std['mean'][0]
        std = mean_std['std'][0]

        self.transform = mytf_fetch1.Compose(
            mytf_fetch1.Normalize(mean=mean, std=std),
            mytf_fetch1.Resize(test_size, test_size),
            mytf_fetch1.ToTensor()
        )

        self.im_list = _make_dataset(im_dir)

    def __getitem__(self, index):
        im_path = self.im_list[index]

        image = cv2.imread(im_path).astype(np.float32)[:, :, ::-1]
        H, W, C = image.shape

        image = self.transform(image)

        name = self.im_list[index].split('\\')[-1]
        if name.endswith('.jpg'):
            name = name.split('.jpg')[0] + '.png'

        return image, (H, W), name, im_path

    def __len__(self):
        return len(self.im_list)


def load_test_data():
    dataset = MyTestDataSet(dataset_dir=cfg.DATASET.TEST_SET)
    dataloader = DataLoader(dataset=dataset, batch_size=1, shuffle=False, num_workers=0)
    logger.warning('Test set: total {} images in dir: {}'.format(dataset.__len__(), cfg.DATASET.TEST_SET))

    return dataloader
