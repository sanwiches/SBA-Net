import sys
import json
import hashlib
import shutil
import subprocess
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import importlib.metadata as metadata

from py_sod_metrics import (
    MAE,
    Emeasure,
    Smeasure,
    Fmeasure,
    WeightedFmeasure
)


out = Path(sys.argv[1])
data = Path(sys.argv[2])
old = Path(sys.argv[3])
project = Path(sys.argv[4])

assert metadata.version("pysodmetrics") == "1.6.2"

ids = sorted(
    p.stem for p in (data / "test/image").glob("*.jpg")
)

assert len(ids) == 600


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def evaluate(pred_dir):

    mae = MAE()
    sm = Smeasure()
    wfm = WeightedFmeasure()
    fm = Fmeasure(beta=0.3)
    em = Emeasure()

    actual = {
        p.stem for p in pred_dir.glob("*.png")
    }

    assert actual == set(ids), (
        str(pred_dir), len(actual)
    )

    gt_dir = data / "test/gt"

    for i, name in enumerate(ids):

        pred = cv2.imread(
            str(pred_dir / (name + ".png")),
            cv2.IMREAD_GRAYSCALE
        )

        gt = cv2.imread(
            str(gt_dir / (name + ".png")),
            cv2.IMREAD_GRAYSCALE
        )

        assert pred is not None
        assert gt is not None
        assert pred.shape == gt.shape
        assert pred.dtype == np.uint8
        assert gt.dtype == np.uint8

        # Preserve original grayscale GT.
        # PySODMetrics normalize=True applies gt > 128
        # internally through prepare_data().

        mae.step(pred, gt)
        sm.step(pred, gt)
        wfm.step(pred, gt)
        fm.step(pred, gt)
        em.step(pred, gt)

        if (i + 1) % 100 == 0:
            print(
                f"Scoring {i+1}/600",
                flush=True
            )

    f_result = fm.get_results()["fm"]
    e_result = em.get_results()["em"]

    return {
        "Images": 600,
        "S-measure": float(sm.get_results()["sm"]),
        "Weighted-F": float(wfm.get_results()["wfm"]),
        "Fmax": float(np.max(f_result["curve"])),
        "Favg": float(np.mean(f_result["curve"])),
        "F-adaptive": float(f_result["adp"]),
        "Emax": float(np.max(e_result["curve"])),
        "Eavg": float(np.mean(e_result["curve"])),
        "E-adaptive": float(e_result["adp"]),
        "MAE": float(mae.get_results()["mae"])
    }


print("\n========== HISTORICAL RECOMPUTATION ==========")

historical = evaluate(old / "predictions")

print(json.dumps(historical, indent=2))

print("\n========== B1 ==========")

b1 = evaluate(out / "B1/predictions")

save_json(out / "B1/metrics.json", b1)

print(json.dumps(b1, indent=2))

print("\n========== R1 ==========")

r1 = evaluate(out / "R1/predictions")

save_json(out / "R1/metrics.json", r1)

print(json.dumps(r1, indent=2))

save_json(
    out / "Historical_20261203_recomputed_metrics.json",
    historical
)

with open(
    old / "metrics/metrics.json",
    encoding="utf-8"
) as f:
    old_record = json.load(f)

keys = [
    "S-measure", "Weighted-F", "Fmax", "Favg",
    "F-adaptive", "Emax", "Eavg", "E-adaptive", "MAE"
]


def delta(a, b):
    return {
        k: float(a[k] - b[k])
        for k in keys
    }


comparison = {
    "Images": 600,
    "Metric_version": "1.6.2",
    "Historical_original": old_record,
    "Historical_recomputed": historical,
    "B1": b1,
    "R1": r1,
    "B1_minus_historical": delta(b1, historical),
    "R1_minus_historical": delta(r1, historical),
    "R1_minus_B1": delta(r1, b1),
    "legacy_record_minus_recomputed": delta(
        old_record, historical
    ),
    "higher_is_better": [
        "S-measure", "Weighted-F", "Fmax", "Favg",
        "F-adaptive", "Emax", "Eavg", "E-adaptive"
    ],
    "lower_is_better": ["MAE"]
}

save_json(out / "comparison.json", comparison)

print("\n========== FINAL COMPARISON ==========")
print(json.dumps(comparison, indent=2, ensure_ascii=False))

# 五图可视化
name = "0004"

original = cv2.imread(
    str(data / "test/image" / (name + ".jpg"))
)

gt = cv2.imread(
    str(data / "test/gt" / (name + ".png")),
    cv2.IMREAD_GRAYSCALE
)

old_pred = cv2.imread(
    str(old / "predictions" / (name + ".png")),
    cv2.IMREAD_GRAYSCALE
)

b1_pred = cv2.imread(
    str(out / "B1/predictions" / (name + ".png")),
    cv2.IMREAD_GRAYSCALE
)

r1_pred = cv2.imread(
    str(out / "R1/predictions" / (name + ".png")),
    cv2.IMREAD_GRAYSCALE
)

panels = [
    ("Original", original),
    ("GT", cv2.cvtColor(gt, cv2.COLOR_GRAY2BGR)),
    ("Historical", cv2.cvtColor(old_pred, cv2.COLOR_GRAY2BGR)),
    ("B1", cv2.cvtColor(b1_pred, cv2.COLOR_GRAY2BGR)),
    ("R1", cv2.cvtColor(r1_pred, cv2.COLOR_GRAY2BGR))
]

rendered = []

for label, image in panels:

    h, w = image.shape[:2]

    image = cv2.resize(
        image,
        (360, int(h * 360 / w)),
        interpolation=cv2.INTER_AREA
    )

    cv2.rectangle(
        image, (0, 0), (360, 32),
        (0, 0, 0), -1
    )

    cv2.putText(
        image, label, (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65, (255, 255, 255), 1
    )

    rendered.append(image)

comparison_image = np.hstack(rendered)

cv2.imwrite(
    str(out / "0004_qualitative_comparison.jpg"),
    comparison_image
)

# 结果归档
record = project / "records/namlab/evaluation_test600_20261209"

record.mkdir(parents=True, exist_ok=True)

for name in [
    "comparison.json",
    "0004_qualitative_comparison.jpg",
    "Historical_20261203_recomputed_metrics.json"
]:
    shutil.copy2(out / name, record / name)

for group in ["B1", "R1"]:
    shutil.copy2(
        out / group / "metrics.json",
        record / (group + "_metrics.json")
    )

shutil.copy2(
    old / "metrics/metrics.json",
    record / "Historical_original_metrics.json"
)

inference = json.load(
    open(out / "inference_manifest.json", encoding="utf-8")
)

manifest = {
    "created_at": datetime.now().astimezone().isoformat(),
    "experiment": "B1/R1 NAMLab loss fusion",
    "test_images": 600,
    "dataset": str(data),
    "model": "SSBANet_Vgg16",
    "input_size": [352, 352],
    "normalization": "S-EOR mean/std",
    "output": "sigmoid(sal_map)",
    "resize": "bilinear, align_corners=False",
    "multi_scale": False,
    "flip": False,
    "prediction_export_per_image_minmax": False,
    "metric_prediction_normalization": "PySODMetrics prepare_data: per-image Min-Max",
    "metric_gt_normalization": "PySODMetrics prepare_data: gt > 128",
    "metric_package": "PySODMetrics 1.6.2",
    "Fmeasure_beta": 0.3,
    "inference": inference,
    "results": {
        "Historical_recomputed": historical,
        "B1": b1,
        "R1": r1
    }
}

save_json(out / "evaluation_manifest.json", manifest)
shutil.copy2(
    out / "evaluation_manifest.json",
    record / "evaluation_manifest.json"
)

readme = """# SBA-Net NAMLab B1/R1 Evaluation

Test set: S-EOR, 600 images.

Model: SSBANet_Vgg16

Input: RGB 352x352.

Normalization: S-EOR mean/std.

Output: sigmoid(sal_map).

Upsampling: bilinear, align_corners=False.

No multi-scale testing and no flip testing.
Inference PNG export does not apply per-image Min-Max.
PySODMetrics applies per-image Min-Max during scoring.
GT is thresholded internally using gt > 128.

Metrics: PySODMetrics 1.6.2.

Groups:
- Historical: 2026-12-03 prediction maps, recomputed.
- B1: Original loss baseline.
- R1: NAMLab region expansion and auxiliary loss.

Full prediction maps remain on the experiment server.
Training checkpoints were not modified.
"""

(record / "README.md").write_text(
    readme, encoding="utf-8"
)

print("\nRESULT RECORD:", record)
print("SCORING COMPLETE")
