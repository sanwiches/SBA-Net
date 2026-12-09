import os
import json
import csv
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np

PROJECT = Path(os.environ["PROJECT"])
PAIR = Path(os.environ["PAIR"])
DATA = Path(os.environ["DATA"])
PRED = Path(os.environ["PRED"])
OUT = Path(os.environ["OUT4"])

OUT.mkdir(parents=True, exist_ok=True)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write_csv(name, rows):
    if not rows:
        return
    with open(OUT / name, "w", encoding="utf-8-sig",
              newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def mean_value(values):
    values = [float(x) for x in values if x is not None]
    return float(np.mean(values)) if values else None


def save_json(name, obj):
    with open(OUT / name, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# ==========================================================
# 1. 训练损失、优化过程和梯度健康分析
# ==========================================================

print("\n========== ANALYSIS 1: TRAINING ==========", flush=True)

train_rows = []
train_health = {}
step_data = {}
epoch_data = {}

for group in ("B1", "R1"):
    epochs = read_jsonl(PAIR / group / "epochs.jsonl")
    steps = read_jsonl(PAIR / group / "steps.jsonl")

    assert len(epochs) == 80
    assert len(steps) == 28000

    epoch_data[group] = epochs
    step_data[group] = steps

    step_by_epoch = defaultdict(list)
    for s in steps:
        step_by_epoch[s["epoch"]].append(s)

    finite_steps = sum(
        bool(s.get("gradients_finite", False)) for s in steps
    )

    for e in epochs:
        base = e.get("baseline_losses_mean", {})
        aux = e.get("auxiliary_raw_BCE_mean", [])
        epoch_steps = step_by_epoch[e["epoch"]]

        row = {
            "group": group,
            "epoch": e["epoch"],
            "lr": e.get("lr_used"),
            "total_loss": e.get("total_loss_mean"),
            "baseline_loss": base.get("loss"),
            "edge_loss": base.get("edge_loss"),
            "loss_ref": base.get("loss_ref"),
            "loss_ref_lsc": base.get("loss_ref_lsc"),
            "smoothLoss_sal_ref": base.get("smoothLoss_sal_ref"),
            "loss_ground": base.get("loss_ground"),
            "loss_boundary": base.get("loss_boundary"),
            "aux_15": aux[0] if len(aux) > 0 else None,
            "aux_30": aux[1] if len(aux) > 1 else None,
            "aux_45": aux[2] if len(aux) > 2 else None,
            "auxiliary_weighted": e.get("auxiliary_weighted_mean"),
            "auxiliary_fraction_of_total": (
                e.get("auxiliary_weighted_mean", 0)
                / e["total_loss_mean"]
                if e.get("total_loss_mean") else None
            ),
            "gradients_finite": e.get(
                "all_losses_gradients_finite"
            ),
            "finite_steps": sum(
                bool(s.get("gradients_finite", False))
                for s in epoch_steps
            ),
            "steps": len(epoch_steps),
            "data_stream_sha256": e.get("data_stream_sha256")
        }

        train_rows.append(row)

    train_health[group] = {
        "epochs": len(epochs),
        "updates": len(steps),
        "finite_gradient_steps": finite_steps,
        "gradient_finite_rate": finite_steps / len(steps),
        "all_epochs_finite": all(
            bool(e.get("all_losses_gradients_finite", False))
            for e in epochs
        ),
        "final_total_loss": epochs[-1]["total_loss_mean"],
        "final_baseline_loss": (
            epochs[-1]["baseline_losses_mean"]["loss"]
        ),
        "final_auxiliary_weighted": (
            epochs[-1]["auxiliary_weighted_mean"]
        )
    }

# 对齐 B1/R1 的训练数据流
b1_fp = [s.get("batch_fingerprint") for s in step_data["B1"]]
r1_fp = [s.get("batch_fingerprint") for s in step_data["R1"]]

fingerprint_match = sum(
    a == b for a, b in zip(b1_fp, r1_fp)
)

stream_match = sum(
    a.get("data_stream_sha256") ==
    b.get("data_stream_sha256")
    for a, b in zip(epoch_data["B1"], epoch_data["R1"])
)

train_health["paired_training"] = {
    "matched_batch_fingerprints": fingerprint_match,
    "total_batches": min(len(b1_fp), len(r1_fp)),
    "fingerprint_match_rate": (
        fingerprint_match / min(len(b1_fp), len(r1_fp))
    ),
    "matched_epoch_stream_hashes": stream_match,
    "total_epochs": 80
}

write_csv("training_epoch_summary.csv", train_rows)
save_json("training_health.json", train_health)

print(json.dumps(train_health, ensure_ascii=False, indent=2))


# ==========================================================
# 2. NAMLab 三层区域监督标签分析
# ==========================================================

print("\n========== ANALYSIS 2: NAMLAB LABELS ==========",
      flush=True)

cfg = json.load(open(PAIR / "R1" / "config.json"))
prep = Path(cfg["preparation_run"])
target_dir = prep / "targets"

npz_files = sorted(target_dir.glob("*.npz"))
assert len(npz_files) == 1400

label_rows = []
pair_stats = defaultdict(lambda: {
    "target_diff": 0,
    "mask_diff": 0,
    "pixels": 0
})

actual_levels = None

for index, path in enumerate(npz_files):
    with np.load(path, allow_pickle=False) as z:
        targets = z["targets"]
        masks = z["masks"]
        levels = z["levels"]

    assert targets.shape == masks.shape
    assert targets.ndim == 3
    assert targets.shape[0] == 3

    levels = [int(x) for x in levels]

    if actual_levels is None:
        actual_levels = levels

    assert levels == actual_levels

    for i, level in enumerate(levels):
        t = targets[i] == 1
        m = masks[i] == 1

        total = t.size
        t1 = int(t.sum())
        m1 = int(m.sum())
        m0 = total - m1
        t1m1 = int((t & m).sum())
        t1m0 = int((t & ~m).sum())

        label_rows.append({
            "image_id": path.stem,
            "level": level,
            "target1_pixels": t1,
            "mask1_pixels": m1,
            "mask0_pixels": m0,
            "mask1_fraction": m1 / total,
            "target1_fraction": t1 / total,
            "target1_given_mask1": (
                t1m1 / m1 if m1 else None
            ),
            "target1_given_mask0": (
                t1m0 / m0 if m0 else None
            ),
            "target1_on_mask1_fraction": (
                t1m1 / t1 if t1 else None
            )
        })

    # 比较不同层的监督图与掩码差异
    for i in range(3):
        for j in range(i + 1, 3):
            key = f"{levels[i]}_vs_{levels[j]}"
            item = pair_stats[key]

            item["target_diff"] += int(
                np.count_nonzero(targets[i] != targets[j])
            )
            item["mask_diff"] += int(
                np.count_nonzero(masks[i] != masks[j])
            )
            item["pixels"] += targets[i].size

write_csv("labels_per_image_layer.csv", label_rows)

layer_summary = []

for level in actual_levels:
    rows = [r for r in label_rows if r["level"] == level]

    layer_summary.append({
        "level": level,
        "images": len(rows),
        "mean_mask1_fraction": mean_value(
            [r["mask1_fraction"] for r in rows]
        ),
        "mean_target1_fraction": mean_value(
            [r["target1_fraction"] for r in rows]
        ),
        "mean_target1_given_mask1": mean_value(
            [r["target1_given_mask1"] for r in rows]
        ),
        "mean_target1_given_mask0": mean_value(
            [r["target1_given_mask0"] for r in rows]
        ),
        "mean_target1_on_mask1_fraction": mean_value(
            [r["target1_on_mask1_fraction"] for r in rows]
        )
    })

write_csv("labels_layer_summary.csv", layer_summary)

pair_summary = []

for key, item in pair_stats.items():
    pair_summary.append({
        "pair": key,
        "target_disagreement_fraction": (
            item["target_diff"] / item["pixels"]
        ),
        "mask_disagreement_fraction": (
            item["mask_diff"] / item["pixels"]
        )
    })

write_csv("labels_pairwise_summary.csv", pair_summary)

# 用训练日志中的 aux_valid_pixels 核验 mask=1 的计数
mask_check = {}

for group in ("B1", "R1"):
    first_step = step_data[group][0]
    sums = np.zeros(3, dtype=np.int64)

    for image_id in first_step["image_ids"]:
        p = target_dir / (image_id + ".npz")
        with np.load(p, allow_pickle=False) as z:
            sums += z["masks"].sum(axis=(1, 2))

    logged = np.asarray(
        first_step["aux_valid_pixels"],
        dtype=np.float64
    )

    mask_check[group] = {
        "image_ids": first_step["image_ids"],
        "npz_mask1_sums": sums.tolist(),
        "logged_aux_valid_pixels": logged.tolist(),
        "exact_match": bool(
            np.allclose(sums, logged, atol=0.01)
        )
    }

save_json("labels_mask_semantics_check.json", {
    "levels": actual_levels,
    "first_batch_check": mask_check,
    "warning": (
        "仅在计数与训练日志一致时，才支持将mask=1解释为"
        "训练代码中的有效监督像素；仍需结合源码确认。"
    )
})

print("Levels:", actual_levels)
print("Label images:", len(npz_files))
print("Layer summary:", layer_summary)
print("Mask check:", mask_check)


# ==========================================================
# 3. 测试集 GT 目标类型分析
# ==========================================================

print("\n========== ANALYSIS 3: GT TYPES ==========", flush=True)

gt_dir = DATA / "test" / "gt"
gt_files = sorted(gt_dir.glob("*.png"))

assert len(gt_files) == 600

gt_rows = []

for path in gt_files:
    gt = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    assert gt is not None

    binary = (gt > 127).astype(np.uint8)
    H, W = binary.shape
    area = int(binary.sum())
    area_ratio = area / (H * W)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    component_count = n - 1

    if area == 0 or component_count == 0:
        largest_area = 0
        aspect_ratio = 0.0
        median_width = 0.0
        thinness_proxy = 0.0
    else:
        component_stats = stats[1:]
        largest_idx = int(
            np.argmax(component_stats[:, cv2.CC_STAT_AREA])
        ) + 1

        largest_area = int(
            stats[largest_idx, cv2.CC_STAT_AREA]
        )

        width = int(stats[largest_idx, cv2.CC_STAT_WIDTH])
        height = int(stats[largest_idx, cv2.CC_STAT_HEIGHT])

        aspect_ratio = max(
            width / max(height, 1),
            height / max(width, 1)
        )

        distance = cv2.distanceTransform(
            (labels == largest_idx).astype(np.uint8),
            cv2.DIST_L2,
            5
        )

        positive_distance = distance[labels == largest_idx]

        median_width = (
            2 * float(np.median(positive_distance))
        )

        thinness_proxy = (
            np.sqrt(largest_area) / max(median_width, 1e-6)
        )

    if area_ratio <= 0.01:
        area_category = "tiny_le_1pct"
    elif area_ratio <= 0.05:
        area_category = "small_1_to_5pct"
    elif area_ratio <= 0.20:
        area_category = "medium_5_to_20pct"
    else:
        area_category = "large_gt_20pct"

    if component_count == 0:
        component_category = "empty"
    elif component_count == 1:
        component_category = "single"
    elif component_count <= 3:
        component_category = "few_2_to_3"
    else:
        component_category = "many_ge_4"

    shape_category = (
        "elongated_thin_proxy"
        if max(aspect_ratio, thinness_proxy) >= 3
        else "compact_other"
    )

    gt_rows.append({
        "image_id": path.stem,
        "height": H,
        "width": W,
        "foreground_pixels": area,
        "foreground_area_ratio": area_ratio,
        "component_count": component_count,
        "largest_component_area": largest_area,
        "largest_component_aspect": aspect_ratio,
        "median_width_proxy": median_width,
        "thinness_proxy": thinness_proxy,
        "area_category": area_category,
        "component_category": component_category,
        "shape_category": shape_category
    })

write_csv("gt_image_categories.csv", gt_rows)

gt_summary = {}

for field in (
    "area_category",
    "component_category",
    "shape_category"
):
    counts = defaultdict(int)
    for r in gt_rows:
        counts[r[field]] += 1
    gt_summary[field] = dict(counts)

save_json("gt_type_summary.json", gt_summary)
print(json.dumps(gt_summary, ensure_ascii=False, indent=2))


# ==========================================================
# 4. B1/R1 预测概率分布与分组效果分析
# ==========================================================

print("\n========== ANALYSIS 4: PREDICTIONS ==========",
      flush=True)

image_ids = {p.stem for p in gt_files}
prediction_rows = []

thresholds = (0.25, 0.50, 0.75)

def calculate_metrics(pred, gt):
    p = pred.astype(np.float32) / 255.0
    g = gt > 127

    result = {
        "mae": float(np.mean(np.abs(p - g))),
        "brier": float(np.mean((p - g) ** 2)),
        "fg_prob_mean": (
            float(p[g].mean()) if g.any() else None
        ),
        "bg_prob_mean": (
            float(p[~g].mean()) if (~g).any() else None
        ),
        "bg_prob_p95": (
            float(np.quantile(p[~g], 0.95))
            if (~g).any() else None
        ),
        "fg_prob_p50": (
            float(np.quantile(p[g], 0.50))
            if g.any() else None
        )
    }

    for threshold in thresholds:
        q = p >= threshold

        tp = int(np.logical_and(q, g).sum())
        fp = int(np.logical_and(q, ~g).sum())
        fn = int(np.logical_and(~q, g).sum())
        tn = int(np.logical_and(~q, ~g).sum())

        recall = tp / max(tp + fn, 1)
        precision = tp / max(tp + fp, 1)
        fpr = fp / max(fp + tn, 1)
        f1 = (
            2 * precision * recall /
            max(precision + recall, 1e-12)
        )
        iou = tp / max(tp + fp + fn, 1)

        suffix = f"{threshold:.2f}"

        result[f"recall@{suffix}"] = recall
        result[f"precision@{suffix}"] = precision
        result[f"fpr@{suffix}"] = fpr
        result[f"f1@{suffix}"] = f1
        result[f"iou@{suffix}"] = iou

    return result


gt_by_id = {r["image_id"]: r for r in gt_rows}

for group in ("B1", "R1"):
    pred_dir = PRED / group / "predictions"
    pred_files = list(pred_dir.glob("*.png"))

    assert len(pred_files) == 600
    assert {p.stem for p in pred_files} == image_ids

    for path in sorted(pred_files):
        image_id = path.stem

        pred = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(
            str(gt_dir / (image_id + ".png")),
            cv2.IMREAD_GRAYSCALE
        )

        assert pred is not None and gt is not None
        assert pred.shape == gt.shape

        metrics = calculate_metrics(pred, gt)
        categories = gt_by_id[image_id]

        prediction_rows.append({
            "image_id": image_id,
            "group": group,
            **{
                k: categories[k]
                for k in (
                    "foreground_area_ratio",
                    "component_count",
                    "area_category",
                    "component_category",
                    "shape_category"
                )
            },
            **metrics
        })

write_csv("prediction_per_image.csv", prediction_rows)

metric_keys = [
    "mae", "brier",
    "fg_prob_mean", "bg_prob_mean", "bg_prob_p95",
    "recall@0.50", "precision@0.50",
    "fpr@0.50", "f1@0.50", "iou@0.50"
]

prediction_summary = []

for group in ("B1", "R1"):
    rows = [r for r in prediction_rows if r["group"] == group]

    summary = {
        "group": group,
        "images": len(rows)
    }

    for key in metric_keys:
        summary[key] = mean_value([r[key] for r in rows])

    prediction_summary.append(summary)

write_csv("prediction_summary.csv", prediction_summary)

# 每张图进行配对比较：R1 - B1
by_key = {
    (r["image_id"], r["group"]): r
    for r in prediction_rows
}

delta_rows = []

for image_id in sorted(image_ids):
    b = by_key[(image_id, "B1")]
    r = by_key[(image_id, "R1")]

    row = {
        "image_id": image_id,
        "area_category": b["area_category"],
        "component_category": b["component_category"],
        "shape_category": b["shape_category"]
    }

    for key in metric_keys:
        bv = b[key]
        rv = r[key]
        row["delta_" + key] = (
            rv - bv
            if bv is not None and rv is not None
            else None
        )

    delta_rows.append(row)

write_csv("paired_deltas_R1_minus_B1.csv", delta_rows)

# 按目标类型比较两组
subgroup_rows = []

for dimension in (
    "area_category",
    "component_category",
    "shape_category"
):
    categories = sorted({
        r[dimension] for r in prediction_rows
    })

    for category in categories:
        for group in ("B1", "R1"):
            rows = [
                r for r in prediction_rows
                if r["group"] == group
                and r[dimension] == category
            ]

            item = {
                "dimension": dimension,
                "category": category,
                "group": group,
                "images": len(rows)
            }

            for key in metric_keys:
                item[key] = mean_value([r[key] for r in rows])

            subgroup_rows.append(item)

write_csv("prediction_subgroups.csv", subgroup_rows)

delta_summary = []

for dimension in (
    "area_category",
    "component_category",
    "shape_category"
):
    categories = sorted({
        r[dimension] for r in delta_rows
    })

    for category in categories:
        rows = [
            r for r in delta_rows
            if r[dimension] == category
        ]

        item = {
            "dimension": dimension,
            "category": category,
            "images": len(rows)
        }

        for key in metric_keys:
            item["delta_" + key] = mean_value(
                [r["delta_" + key] for r in rows]
            )

        delta_summary.append(item)

write_csv("paired_subgroup_deltas.csv", delta_summary)

save_json("prediction_analysis_summary.json", {
    "overall": prediction_summary,
    "thresholds": list(thresholds),
    "paired_delta_direction": "R1 minus B1",
    "subgroup_definitions": {
        "area": "GT foreground area: <=1%, 1-5%, 5-20%, >20%",
        "components": "GT connected components: 1, 2-3, >=4",
        "shape": (
            "exploratory proxy based on largest component "
            "aspect ratio and distance-transform width"
        )
    }
})

# ==========================================================
# 训练曲线绘图（可选）
# ==========================================================

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_metrics = [
        ("total_loss", "Total Loss"),
        ("baseline_loss", "Baseline Loss"),
        ("auxiliary_weighted", "Weighted Auxiliary Loss"),
        ("lr", "Learning Rate")
    ]

    for metric, title in plot_metrics:
        plt.figure(figsize=(9, 5))

        for group in ("B1", "R1"):
            rows = [
                r for r in train_rows if r["group"] == group
            ]

            plt.plot(
                [r["epoch"] for r in rows],
                [r[metric] for r in rows],
                label=group
            )

        plt.xlabel("Epoch")
        plt.ylabel(title)
        plt.title(title)
        plt.legend()
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(
            OUT / ("training_" + metric + ".png"),
            dpi=180
        )
        plt.close()

    print("Training plots: PASS")

except ImportError:
    print("Matplotlib unavailable; CSV analysis still complete.")

# ==========================================================
# 汇总
# ==========================================================

summary = {
    "experiment": "SBA-Net B1/R1 NAMLab",
    "model": "SSBANet_Vgg16",
    "test_images": 600,
    "train_images": 1400,
    "levels": actual_levels,
    "training": train_health,
    "label_layer_summary": layer_summary,
    "label_pairwise_summary": pair_summary,
    "mask_semantics_check": mask_check,
    "gt_type_summary": gt_summary,
    "prediction_summary": prediction_summary,
    "note": (
        "Mask semantics require matching the exact training "
        "implementation. This script does not calculate "
        "gradient norms or gradient cosine similarity."
    )
}

save_json("summary.json", summary)

readme = """
# SBA-Net + NAMLab Four-Part Analysis

1. Training logs and gradient finite-status.
2. NAMLab targets/masks/levels statistics.
3. GT object size, connected components and shape proxies.
4. B1/R1 prediction distribution and paired comparisons.

All analyses are read-only.
No checkpoints, training data or predictions were modified.

Important:
- Mask semantics must be confirmed against training source.
- Thinness is an exploratory geometric proxy.
- Gradient norms and gradient cosine similarity are
  not inferred from finite-gradient flags.
- Prediction metrics use grayscale probability maps
  and thresholds 0.25, 0.50 and 0.75.
"""

(OUT / "README.md").write_text(readme, encoding="utf-8")

print("\n========== ALL FOUR ANALYSES COMPLETE ==========")
print("OUTPUT:", OUT)
print("SUMMARY:", OUT / "summary.json")
