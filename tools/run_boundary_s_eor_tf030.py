import os
import sys
import time
import torch
import multiprocessing
from types import SimpleNamespace

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.insert(0, PROJECT_ROOT)

from config.config import cfg
from core.train import make_boundary_label

# 原始数据集
DATA = (
    "/home/data2/XintongHu/GeleNet/datasets/"
    "weak_downloads_20261119/SBA-Net_S-EOR/"
    "inspection_extracted_v1/S-EOR/train"
)

MEAN = (
    "/home/data2/XintongHu/GeleNet/datasets/"
    "weak_downloads_20261119/SBA-Net_S-EOR/"
    "inspection_extracted_v1/S-EOR/S-EOR-mean-std.mat"
)

# 使用已经完成的CAM，不重新生成
CAM_DIR = (
    "/home/data2/XintongHu/GeleNet/experiments/"
    "sbanet_s_eor_prep_20261203_024551/cam"
)


def main():

    # GPU安全检查
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "1"
    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1

    print("GPU:", torch.cuda.get_device_name(0), flush=True)

    assert os.path.isdir(DATA)
    assert os.path.isfile(MEAN)
    assert os.path.isdir(CAM_DIR)

    # 检查CAM数量
    cam_files = [
        f for f in os.listdir(CAM_DIR)
        if f.endswith(".npy")
    ]

    assert len(cam_files) == 1400, (
        f"CAM数量异常: {len(cam_files)}"
    )

    # 新建独立实验目录
    ts = time.strftime("%Y%m%d_%H%M%S")

    EXP = (
        "/home/data2/XintongHu/GeleNet/experiments/"
        "sbanet_s_eor_boundary_tf030_" + ts
    )

    cam_vis_dir = os.path.join(EXP, "cam_vis")
    boundary_label_dir = os.path.join(EXP, "boundary_label")

    os.makedirs(cam_vis_dir, exist_ok=False)
    os.makedirs(boundary_label_dir, exist_ok=False)

    # 配置数据集
    cfg.DATASET.TRAIN_SET = DATA
    cfg.DATASET.MEAN_STD = MEAN

    # 只生成Boundary，不运行make_cam
    args = SimpleNamespace(
        seed=5,

        cam_weights_name="NOT_USED_CAM_ALREADY_EXISTS",
        cam_out_dir=CAM_DIR,
        cam_vis_dir=cam_vis_dir,
        boundary_label_dir=boundary_label_dir,

        # 论文参数
        conf_fg_thres=0.30,
        conf_bg_thres=0.07,

        window_size=13,
        theta_scale=0.30,
        theta_diff=0.10,

        boundary_labels={
            "BG": 0,
            "FG": 50,
            "BOUNDARY_FG_FG": 100,
            "BOUNDARY_FG_BG": 150,
            "IGNORE": 200
        }
    )

    print("=" * 70, flush=True)
    print("S-EOR BOUNDARY REGENERATION", flush=True)
    print("CAM:", CAM_DIR, flush=True)
    print("CAM数量:", len(cam_files), flush=True)
    print("前景阈值:", args.conf_fg_thres, flush=True)
    print("背景阈值:", args.conf_bg_thres, flush=True)
    print("Window:", args.window_size, flush=True)
    print("theta_scale:", args.theta_scale, flush=True)
    print("theta_diff:", args.theta_diff, flush=True)
    print("GPU: Physical GPU 1", flush=True)
    print("输出目录:", EXP, flush=True)
    print("=" * 70, flush=True)

    print("\n开始重新生成Boundary Label...", flush=True)

    make_boundary_label.run(args)

    # 检查生成数量
    boundaries = [
        f for f in os.listdir(boundary_label_dir)
        if f.endswith(".png")
    ]

    assert len(boundaries) == 1400, (
        f"Boundary数量异常: {len(boundaries)}"
    )

    print("\nBOUNDARY REGENERATION DONE", flush=True)
    print("Boundary数量:", len(boundaries), flush=True)
    print("实验目录:", EXP, flush=True)
    print("Boundary目录:", boundary_label_dir, flush=True)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
