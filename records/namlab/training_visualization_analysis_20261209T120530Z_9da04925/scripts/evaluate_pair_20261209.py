import sys
import json
import time
import hashlib
from pathlib import Path

import cv2
import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F

from model.networks.SSBANet import SSBANet_Vgg16


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


pair = Path(sys.argv[1])
data = Path(sys.argv[2])
out = Path(sys.argv[3])

device = torch.device("cuda:0")

assert torch.cuda.is_available()

print("GPU:", torch.cuda.get_device_name(0), flush=True)

images = sorted((data / "test/image").glob("*.jpg"))

gt_ids = {
    p.stem for p in (data / "test/gt").glob("*.png")
}

ids = [p.stem for p in images]

assert len(images) == 600
assert len(set(ids)) == 600
assert set(ids) == gt_ids

mat = sio.loadmat(str(data / "S-EOR-mean-std.mat"))

mean = mat["mean"].reshape(-1).astype(np.float32)
std = mat["std"].reshape(-1).astype(np.float32)

assert mean.shape == (3,)
assert std.shape == (3,)
assert np.all(std > 0)

all_summaries = {}

for group in ("B1", "R1"):

    print("\n==========", group, "==========", flush=True)

    ckpt_path = (
        pair / group / "checkpoints" / "80-ckpt.pth"
    )

    pred_dir = out / group / "predictions"
    pred_dir.mkdir(parents=True)

    ckpt = torch.load(
        str(ckpt_path),
        map_location="cpu"
    )

    model = SSBANet_Vgg16()

    result = model.load_state_dict(
        ckpt["net"], strict=True
    )

    assert not result.missing_keys
    assert not result.unexpected_keys

    model = model.to(device)
    model.eval()

    del ckpt

    times = []
    start_all = time.time()

    log_path = out / group / "inference.log"

    with open(log_path, "w", encoding="utf-8") as log:

        for i, img_path in enumerate(images):

            name = img_path.stem

            bgr = cv2.imread(str(img_path))
            assert bgr is not None

            H, W = bgr.shape[:2]

            # 原作者测试预处理
            rgb = cv2.cvtColor(
                bgr, cv2.COLOR_BGR2RGB
            ).astype(np.float32)

            image = rgb / np.float32(255.0)
            image = (image - mean) / std

            image = cv2.resize(
                image,
                (352, 352),
                interpolation=cv2.INTER_LINEAR
            )

            image = np.ascontiguousarray(
                image.transpose(2, 0, 1)
            )

            tensor = torch.from_numpy(
                image
            ).unsqueeze(0).to(device)

            torch.cuda.synchronize()
            t0 = time.time()

            with torch.no_grad():

                boundary_map, sal_map = model(tensor)

                assert sal_map.ndim == 4
                assert sal_map.shape[1] == 1

                sal_map = F.interpolate(
                    sal_map,
                    size=(H, W),
                    mode="bilinear",
                    align_corners=False
                )

                probability = torch.sigmoid(
                    sal_map[0, 0]
                ).cpu().numpy()

            torch.cuda.synchronize()

            times.append(time.time() - t0)

            assert np.isfinite(probability).all()

            # 不做逐图 Min-Max
            prediction = np.uint8(
                np.clip(probability * 255.0, 0, 255)
            )

            assert prediction.shape == (H, W)

            save_path = pred_dir / (name + ".png")

            assert cv2.imwrite(
                str(save_path), prediction
            )

            if (i + 1) % 50 == 0:

                message = (
                    f"{group}: {i+1}/600"
                )

                print(message, flush=True)
                log.write(message + "\n")
                log.flush()

    actual = {
        p.stem for p in pred_dir.glob("*.png")
    }

    assert actual == set(ids)

    summary = {
        "group": group,
        "images": len(actual),
        "state": "completed",
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": sha256(ckpt_path),
        "strict_loading": True,
        "model": "SSBANet_Vgg16",
        "input_size": [352, 352],
        "normalization_mean": mean.tolist(),
        "normalization_std": std.tolist(),
        "output": str(pred_dir),
        "gpu": torch.cuda.get_device_name(0),
        "inference_seconds": time.time() - start_all,
        "mean_seconds_per_image": float(np.mean(times)),
        "align_corners": False,
        "sigmoid": True,
        "per_image_minmax": False
    }

    with open(
        out / group / "inference_summary.json",
        "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    all_summaries[group] = summary

    print(
        json.dumps(summary, indent=2),
        flush=True
    )

    del model
    torch.cuda.empty_cache()

with open(
    out / "inference_manifest.json",
    "w", encoding="utf-8"
) as f:
    json.dump(
        all_summaries, f,
        indent=2, ensure_ascii=False
    )

print("\nB1/R1 FULL INFERENCE PASSED")
