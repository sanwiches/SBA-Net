#!/usr/bin/env python3
"""Create four-panel B1/R1 qualitative diagnostics and per-image error summaries.

This is a diagnostic tool, not a replacement for the official PySODMetrics
600-image evaluation. GT binarization follows PySODMetrics (gt > 128);
thresholded prediction statistics are only used to rank examples for inspection.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


def read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def pixel_diagnostics(pred: np.ndarray, gt: np.ndarray, threshold: int) -> dict:
    pred_fg = pred >= threshold
    # Match PySODMetrics 1.6.2 prepare_data exactly: foreground iff GT > 128.
    gt_fg = gt > 128
    gt_binary = gt_fg.astype(np.uint8) * 255
    tp = int(np.logical_and(pred_fg, gt_fg).sum())
    fp = int(np.logical_and(pred_fg, ~gt_fg).sum())
    fn = int(np.logical_and(~pred_fg, gt_fg).sum())
    bg = int((~gt_fg).sum())
    fg = int(gt_fg.sum())
    union = tp + fp + fn
    return {
        # Compare against the same binarized GT used by the official metric loader.
        "mae": float(np.abs(pred.astype(np.float32) - gt_binary.astype(np.float32)).mean() / 255.0),
        "fg_recall": (tp / fg) if fg else None,
        "bg_fpr": (fp / bg) if bg else None,
        "precision": (tp / (tp + fp)) if (tp + fp) else None,
        "iou": (tp / union) if union else None,
        "tp": tp, "fp": fp, "fn": fn,
        "fg_pixels": fg, "bg_pixels": bg,
    }


def resize_panel(image: np.ndarray, width: int) -> np.ndarray:
    h, w = image.shape[:2]
    out_h = max(1, int(round(h * width / w)))
    interpolation = cv2.INTER_AREA if width < w else cv2.INTER_LINEAR
    return cv2.resize(image, (width, out_h), interpolation=interpolation)


def render_case(row: dict, data: Path, pred_root: Path, case_dir: Path, panel_width: int) -> str:
    name = row["image_id"]
    original = cv2.imread(str(data / "test/image" / f"{name}.jpg"), cv2.IMREAD_COLOR)
    gt = read_gray(data / "test/gt" / f"{name}.png")
    b1 = read_gray(pred_root / "B1/predictions" / f"{name}.png")
    r1 = read_gray(pred_root / "R1/predictions" / f"{name}.png")
    if original is None:
        raise FileNotFoundError(data / "test/image" / f"{name}.jpg")
    if original.shape[:2] != gt.shape or b1.shape != gt.shape or r1.shape != gt.shape:
        raise ValueError(f"Shape mismatch for {name}: image={original.shape[:2]}, gt={gt.shape}, B1={b1.shape}, R1={r1.shape}")

    # Display the exact binary GT mask used by the diagnostic metrics.
    gt_binary = (gt > 128).astype(np.uint8) * 255
    panels = [
        ("Original", original),
        ("GT", cv2.cvtColor(gt_binary, cv2.COLOR_GRAY2BGR)),
        ("B1", cv2.cvtColor(b1, cv2.COLOR_GRAY2BGR)),
        ("R1", cv2.cvtColor(r1, cv2.COLOR_GRAY2BGR)),
    ]
    rendered = []
    target_h = None
    for label, image in panels:
        image = resize_panel(image, panel_width)
        if target_h is None:
            target_h = image.shape[0]
        elif image.shape[0] != target_h:
            image = cv2.resize(image, (panel_width, target_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(image, (0, 0), (panel_width, 30), (0, 0, 0), -1)
        cv2.putText(image, label, (9, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        rendered.append(image)

    header_h = 52
    canvas = np.zeros((target_h + header_h, panel_width * 4, 3), dtype=np.uint8)
    canvas[header_h:, :, :] = np.hstack(rendered)
    title = (
        f"{name} | R1-B1: dMAE={row['delta_mae']:+.5f}, "
        f"dRecall={row['delta_fg_recall']:+.4f}, dBG-FP={row['delta_bg_fpr']:+.4f}"
    )
    cv2.putText(canvas, title[:150], (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, row.get("selection_reasons", "")[:150], (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (210, 210, 210), 1, cv2.LINE_AA)
    path = case_dir / f"{name}_four_panel.jpg"
    if not cv2.imwrite(str(path), canvas):
        raise RuntimeError(f"Failed to write {path}")
    return path.name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="S-EOR root containing test/image and test/gt")
    parser.add_argument("--pred-root", type=Path, required=True, help="Folder containing B1/predictions and R1/predictions")
    parser.add_argument("--out", type=Path, required=True, help="New output directory; must not already exist")
    parser.add_argument("--threshold", type=int, default=128)
    parser.add_argument("--panel-width", type=int, default=320)
    parser.add_argument("--cases-per-category", type=int, default=3)
    args = parser.parse_args()

    data, pred_root, out = args.data.resolve(), args.pred_root.resolve(), args.out.resolve()
    if not 0 <= args.threshold <= 255:
        parser.error("--threshold must be in [0,255]")
    if args.panel_width < 64 or args.cases_per_category < 1:
        parser.error("--panel-width must be >=64 and --cases-per-category >=1")
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing analysis directory: {out}")

    image_dir, gt_dir = data / "test/image", data / "test/gt"
    b1_dir, r1_dir = pred_root / "B1/predictions", pred_root / "R1/predictions"
    for path in (image_dir, gt_dir, b1_dir, r1_dir):
        if not path.is_dir():
            raise FileNotFoundError(path)

    image_ids = sorted(p.stem for p in image_dir.glob("*.jpg"))
    expected = set(image_ids)
    if len(image_ids) != 600 or len(expected) != 600:
        raise ValueError(f"Expected exactly 600 unique test images; found {len(image_ids)}")
    for label, directory in (("GT", gt_dir), ("B1", b1_dir), ("R1", r1_dir)):
        ids = {p.stem for p in directory.glob("*.png")}
        if ids != expected:
            raise ValueError(f"{label} filename mismatch: missing={sorted(expected-ids)[:10]}, extra={sorted(ids-expected)[:10]}")

    rows = []
    for index, name in enumerate(image_ids, 1):
        gt = read_gray(gt_dir / f"{name}.png")
        b1 = read_gray(b1_dir / f"{name}.png")
        r1 = read_gray(r1_dir / f"{name}.png")
        if b1.shape != gt.shape or r1.shape != gt.shape:
            raise ValueError(f"Prediction/GT shape mismatch for {name}")
        m1, m2 = pixel_diagnostics(b1, gt, args.threshold), pixel_diagnostics(r1, gt, args.threshold)
        rows.append({
            "image_id": name,
            "B1_mae": m1["mae"], "R1_mae": m2["mae"], "delta_mae": m2["mae"] - m1["mae"],
            "B1_fg_recall": m1["fg_recall"], "R1_fg_recall": m2["fg_recall"],
            "delta_fg_recall": (m2["fg_recall"] - m1["fg_recall"]) if m1["fg_recall"] is not None and m2["fg_recall"] is not None else None,
            "B1_bg_fpr": m1["bg_fpr"], "R1_bg_fpr": m2["bg_fpr"],
            "delta_bg_fpr": (m2["bg_fpr"] - m1["bg_fpr"]) if m1["bg_fpr"] is not None and m2["bg_fpr"] is not None else None,
            "B1_precision": m1["precision"], "R1_precision": m2["precision"],
            "B1_iou": m1["iou"], "R1_iou": m2["iou"],
            "B1_tp": m1["tp"], "B1_fp": m1["fp"], "B1_fn": m1["fn"],
            "R1_tp": m2["tp"], "R1_fp": m2["fp"], "R1_fn": m2["fn"],
            "fg_pixels": m1["fg_pixels"], "bg_pixels": m1["bg_pixels"],
            "selection_reasons": "",
        })
        if index % 100 == 0:
            print(f"Processed {index}/600", flush=True)

    selections = defaultdict(list)

    def select(category: str, key: str, reverse: bool, condition, count: int) -> None:
        pool = [r for r in rows if r[key] is not None and condition(r[key])]
        pool.sort(key=lambda r: r[key], reverse=reverse)
        for row in pool[:count]:
            selections[row["image_id"]].append(category)

    n = args.cases_per_category
    select("R1_MAE_improved", "delta_mae", False, lambda x: x < 0, n)
    select("R1_MAE_regressed", "delta_mae", True, lambda x: x > 0, n)
    select("R1_background_FP_reduced", "delta_bg_fpr", False, lambda x: x < 0, n)
    select("R1_background_FP_increased", "delta_bg_fpr", True, lambda x: x > 0, n)
    select("R1_foreground_recall_dropped", "delta_fg_recall", False, lambda x: x < 0, n)
    select("R1_foreground_recall_increased", "delta_fg_recall", True, lambda x: x > 0, n)

    selected_rows = []
    for row in rows:
        reasons = selections.get(row["image_id"])
        if reasons:
            row["selection_reasons"] = ";".join(reasons)
            selected_rows.append(row)

    out.mkdir(parents=True, exist_ok=False)
    case_dir = out / "cases"
    case_dir.mkdir()
    fields = list(rows[0].keys())
    with (out / "per_image_diagnostics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    selected_fields = ["image_id", "selection_reasons", "B1_mae", "R1_mae", "delta_mae",
                       "B1_fg_recall", "R1_fg_recall", "delta_fg_recall",
                       "B1_bg_fpr", "R1_bg_fpr", "delta_bg_fpr"]
    with (out / "selected_cases.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=selected_fields)
        writer.writeheader()
        for row in selected_rows:
            writer.writerow({k: row[k] for k in selected_fields})

    rendered = []
    for row in selected_rows:
        filename = render_case(row, data, pred_root, case_dir, args.panel_width)
        rendered.append({"image_id": row["image_id"], "file": f"cases/{filename}", "reasons": row["selection_reasons"]})

    def macro_mean(key: str):
        values = [r[key] for r in rows if r[key] is not None]
        return float(np.mean(values)) if values else None

    summary = {
        "created_at": datetime.now().astimezone().isoformat(),
        "experiment": "SBA-Net NAMLab B1/R1 qualitative diagnostics",
        "test_images": len(rows),
        "diagnostic_prediction_threshold": args.threshold,
        "gt_foreground_threshold": 128,
        "gt_foreground_rule": "gt > 128 (matches PySODMetrics 1.6.2 prepare_data)",
        "official_metrics_recomputed": False,
        "diagnostic_metrics": {
            "definition": "Per-image pixel MAE and thresholded foreground recall/background false-positive rate, precision and IoU.",
            "warning": "Thresholded pixel statistics only rank examples for visual inspection; they are not official PySODMetrics benchmark scores.",
            "macro_mean": {
                "B1_mae": macro_mean("B1_mae"), "R1_mae": macro_mean("R1_mae"),
                "B1_fg_recall": macro_mean("B1_fg_recall"), "R1_fg_recall": macro_mean("R1_fg_recall"),
                "B1_bg_fpr": macro_mean("B1_bg_fpr"), "R1_bg_fpr": macro_mean("R1_bg_fpr"),
            },
        },
        "selected_case_count": len(selected_rows),
        "selected_cases": rendered,
        "selection_categories": {k: sum(k in v for v in selections.values()) for k in sorted({c for v in selections.values() for c in v})},
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    readme = f"""# B1/R1 qualitative diagnostics

- Test split: S-EOR test, 600 images.
- Four panels per case: Original / GT / B1 / R1.
- Prediction threshold for binary diagnostics: {args.threshold}/255.
- GT foreground rule: pixel value strictly greater than 128/255, matching PySODMetrics 1.6.2.
- Per-image MAE compares predictions against this binarized GT; foreground recall, background false-positive rate, precision and IoU use the same mask.
- Case selection: largest per-image MAE changes, background false-positive changes, and foreground-recall changes.
- These thresholded per-image statistics are diagnostic ranking signals only. They do not replace or alter the official 600-image PySODMetrics 1.6.2 evaluation.
- No training, checkpoint loading, checkpoint modification, or prediction generation is performed by this script.

Files:
- per_image_diagnostics.csv: all 600 image-level diagnostic rows.
- selected_cases.csv: selected case IDs and selection reasons.
- cases/: four-panel Original/GT/B1/R1 images.
- summary.json: selection metadata and macro diagnostic means.
"""
    (out / "README.md").write_text(readme, encoding="utf-8")
    print("VISUAL_ANALYSIS_COMPLETE")
    print("Output:", out)
    print("Selected cases:", len(selected_rows))
    for item in rendered:
        print(item["image_id"], item["reasons"], item["file"])


if __name__ == "__main__":
    main()
