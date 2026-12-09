#!/usr/bin/env python3
"""Create paired B1/R1 test diagnostics and NAMLab three-level training panels.

This is a read-only analysis of the frozen D1 predictions and prepared targets.
It never loads a model, checkpoint, optimizer, or dense training GT.
"""
import argparse
import csv
import datetime
import hashlib
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import py_sod_metrics as sod

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = Path("/home/data2/XintongHu/SBA-Net/datasets/SBA-Net_S-EOR/inspection_extracted_v1/S-EOR")
DEFAULT_PREP = Path("/home/data2/XintongHu/SBA-Net-NAMLab/runs/preflight_20261204T115718Z_cb898baf")
DEFAULT_B1 = ROOT / "runs/d1/evaluation_B1_20261209T074641Z_8fb02743"
DEFAULT_R1 = ROOT / "runs/d1/evaluation_R1_20261209T075810Z_2c660192"
TRAIN_SAMPLES = ["0001", "0002", "0003", "0010", "0017", "0018"]
LEVELS = [15, 30, 45]
FG_COLOR = (235, 65, 65)
BG_COLOR = (65, 135, 235)
SCR_FG_COLOR = (235, 0, 210)
SCR_BG_COLOR = (255, 205, 0)
RESAMPLE = getattr(Image, "Resampling", Image).LANCZOS


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def file_map(directory, suffix):
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(str(directory))
    result = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() == suffix.lower():
            if path.stem in result:
                raise RuntimeError("Duplicate image ID: " + path.stem)
            result[path.stem] = path
    return result


def fingerprint(mapping):
    h = hashlib.sha256()
    for key, path in sorted(mapping.items()):
        h.update(path.name.encode("utf-8") + b"\0" + bytes.fromhex(sha256(path)))
    return h.hexdigest()


def read_gray(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def metric_pair(pred, truth):
    f_metric = sod.Fmeasure(beta=0.3)
    mae_metric = sod.MAE()
    f_metric.step(pred=pred, gt=truth, normalize=True)
    mae_metric.step(pred=pred, gt=truth, normalize=True)
    f_adaptive = float(f_metric.get_results()["fm"]["adp"])
    mae = float(mae_metric.get_results()["mae"])
    if not math.isfinite(f_adaptive) or not math.isfinite(mae):
        raise RuntimeError("Non-finite per-image metric")
    return f_adaptive, mae


def normalize_prediction_for_display(pred):
    values = pred.astype(np.float32)
    low = float(values.min())
    high = float(values.max())
    if high > low:
        values = (values - low) * (255.0 / (high - low))
    else:
        values = np.zeros_like(values)
    return np.clip(values, 0, 255).astype(np.uint8)


def adaptive_binary(pred):
    normalized = normalize_prediction_for_display(pred)
    threshold = min(2.0 * float(normalized.mean()), 255.0)
    return normalized >= threshold, threshold


def shape_features(gt):
    binary = (gt > 127).astype(np.uint8)
    foreground = int(binary.sum())
    total = int(binary.size)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    components = max(0, int(count) - 1)
    largest_area = 0
    aspect = 0.0
    compactness = 0.0
    if components:
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest_label = int(np.argmax(areas)) + 1
        largest_area = int(stats[largest_label, cv2.CC_STAT_AREA])
        width = int(stats[largest_label, cv2.CC_STAT_WIDTH])
        height = int(stats[largest_label, cv2.CC_STAT_HEIGHT])
        if min(width, height) > 0:
            aspect = float(max(width, height)) / float(min(width, height))
        component = (labels == largest_label).astype(np.uint8)
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perimeter = float(sum(cv2.arcLength(c, True) for c in contours))
        if perimeter > 0:
            compactness = float(4.0 * math.pi * largest_area / (perimeter * perimeter))
    return {
        "gt_fg_pixels": foreground,
        "gt_fg_ratio": float(foreground / total) if total else 0.0,
        "gt_components_8conn": components,
        "gt_largest_component_ratio": float(largest_area / foreground) if foreground else 0.0,
        "gt_largest_bbox_aspect": aspect,
        "gt_largest_compactness": compactness,
        "thin_shape_score": float(math.log1p(aspect) * (1.0 - min(compactness, 1.0))) if foreground else 0.0,
    }


def percentile_rank(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks / max(len(values) - 1, 1)


def take_ids(rows, key, count, reverse=True, predicate=None):
    selected = [row for row in rows if predicate is None or predicate(row)]
    selected.sort(key=lambda row: row[key], reverse=reverse)
    return [row["image_id"] for row in selected[:count]]


def choose_cases(rows):
    ids = [row["image_id"] for row in rows]
    d_mae = np.asarray([row["delta_mae"] for row in rows], dtype=np.float64)
    d_f = np.asarray([row["delta_f_adaptive"] for row in rows], dtype=np.float64)
    rank_mae = percentile_rank(d_mae)
    rank_f = percentile_rank(-d_f)
    improve_mae = percentile_rank(-d_mae)
    improve_f = percentile_rank(d_f)
    scale_mae = float(np.std(d_mae)) or 1.0
    scale_f = float(np.std(d_f)) or 1.01
    for i, row in enumerate(rows):
        row["mae_degradation_percentile"] = float(rank_mae[i])
        row["f_degradation_percentile"] = float(rank_f[i])
        row["combined_degradation_score"] = float((rank_mae[i] + rank_f[i]) / 2.0)
        row["combined_improvement_score"] = float((improve_mae[i] + improve_f[i]) / 2.0)
        row["neutral_distance"] = float(abs(d_mae[i]) / scale_mae + abs(d_f[i]) / scale_f)

    groups = {}
    groups["both_metrics_worse"] = take_ids(
        rows, "combined_degradation_score", 15, True,
        lambda r: r["delta_mae"] > 0 and r["delta_f_adaptive"] < 0)
    groups["largest_mae_increase"] = take_ids(rows, "delta_mae", 8, True)
    groups["largest_f_drop"] = take_ids(rows, "delta_f_adaptive", 8, False)
    groups["strongest_improvement"] = take_ids(rows, "combined_improvement_score", 8, True)
    groups["near_neutral"] = take_ids(rows, "neutral_distance", 8, False)
    groups["small_foreground"] = take_ids(
        rows, "gt_fg_ratio", 5, False, lambda r: r["gt_fg_pixels"] > 0)
    groups["large_foreground"] = take_ids(rows, "gt_fg_ratio", 5, True)
    groups["many_components"] = take_ids(rows, "gt_components_8conn", 5, True)
    groups["thin_or_elongated"] = take_ids(
        rows, "thin_shape_score", 5, True, lambda r: r["gt_largest_bbox_aspect"] > 1.0)

    memberships = {sid: [] for sid in ids}
    for group, selected in groups.items():
        for sid in selected:
            memberships[sid].append(group)
    for row in rows:
        row["selected_groups"] = memberships[row["image_id"]]
    selected_ids = [sid for sid in ids if memberships[sid]]
    selected_ids.sort(
        key=lambda sid: next(r["combined_degradation_score"] for r in rows if r["image_id"] == sid),
        reverse=True)
    return groups, selected_ids


def load_font(size=18):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def fit_panel(array, max_size=(320, 320)):
    image = Image.fromarray(array)
    if image.mode != "RGB":
        image = image.convert("RGB")
    image.thumbnail(max_size, RESAMPLE)
    return image


def make_test_panel(sid, image_path, gt_path, b1_path, r1_path, row, destination):
    original = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    gt = read_gray(gt_path)
    b1 = read_gray(b1_path)
    r1 = read_gray(r1_path)
    if original.shape[:2] != gt.shape or gt.shape != b1.shape or gt.shape != r1.shape:
        raise RuntimeError("Native image/GT/prediction shape mismatch for " + sid)

    gt_bin = gt > 127
    b1_bin, b1_threshold = adaptive_binary(b1)
    r1_bin, r1_threshold = adaptive_binary(r1)

    def error_map(pred_bin):
        result = np.zeros((gt.shape[0], gt.shape[1], 3), dtype=np.uint8)
        result[:] = (24, 24, 24)
        result[pred_bin & ~gt_bin] = (255, 65, 65)   # false positive
        result[~pred_bin & gt_bin] = (45, 155, 255)  # false negative
        return result

    panels = [
        ("Original", original),
        ("Dense GT", np.repeat(gt_bin[:, :, None] * 255, 3, axis=2).astype(np.uint8)),
        ("B1 prediction", np.repeat(b1[:, :, None], 3, axis=2)),
        ("R1 prediction", np.repeat(r1[:, :, None], 3, axis=2)),
        ("B1 error: FP red / FN blue", error_map(b1_bin)),
        ("R1 error: FP red / FN blue", error_map(r1_bin)),
    ]

    tile_w, tile_h, header_h = 360, 390, 48
    title_h = 76
    canvas = Image.new("RGB", (tile_w * 3, title_h + tile_h * 2), (248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    font = load_font(17)
    small = load_font(14)
    title = (
        "ID {} | dMAE={:+.5f} | dF-adaptive={:+.5f} | degradation rank={:.3f}"
        .format(sid, row["delta_mae"], row["delta_f_adaptive"], row["combined_degradation_score"])
    )
    draw.text((14, 10), title, fill=(15, 15, 15), font=font)
    draw.text((14, 39), "Error maps use each prediction's adaptive threshold; FP=red, FN=blue.",
              fill=(75, 75, 75), font=small)
    for index, (label, array) in enumerate(panels):
        col = index % 3
        line = index // 3
        x = col * tile_w
        y = title_h + line * tile_h
        draw.text((x + 12, y + 8), label, fill=(20, 20, 20), font=font)
        fitted = fit_panel(array, (330, 325))
        px = x + (tile_w - fitted.width) // 2
        py = y + header_h + (325 - fitted.height) // 2
        canvas.paste(fitted, (px, py))
    canvas.save(destination, quality=95)


def colorize_scribble(scr):
    result = np.full((scr.shape[0], scr.shape[1], 3), 245, dtype=np.uint8)
    result[scr == 1] = SCR_FG_COLOR
    result[scr == 2] = SCR_BG_COLOR
    return result


def colorize_layer(target, mask, scr):
    result = np.full((target.shape[0], target.shape[1], 3), 225, dtype=np.uint8)
    valid = mask.astype(bool)
    result[valid & (target == 1)] = FG_COLOR
    result[valid & (target == 0)] = BG_COLOR
    # Scribbles are disjoint from auxiliary masks and are shown in distinct colors.
    result[scr == 1] = SCR_FG_COLOR
    result[scr == 2] = SCR_BG_COLOR
    return result


def make_train_panel(sid, image_path, scribble_path, cache_path, record, destination):
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    scribble_bgr = cv2.imread(str(scribble_path), cv2.IMREAD_COLOR)
    if image_bgr is None or scribble_bgr is None:
        raise RuntimeError("Cannot decode training image/scribble for " + sid)
    if not np.all(scribble_bgr == scribble_bgr[:, :, :1]):
        raise RuntimeError("Scribble channels differ for " + sid)
    scr_native = scribble_bgr[:, :, 0]
    if not np.isin(scr_native, [0, 1, 2]).all():
        raise RuntimeError("Unexpected scribble encoding for " + sid)
    image = cv2.cvtColor(
        cv2.resize(image_bgr, (352, 352), interpolation=cv2.INTER_LINEAR),
        cv2.COLOR_BGR2RGB)
    scr = cv2.resize(scr_native, (352, 352), interpolation=cv2.INTER_NEAREST)

    with np.load(str(cache_path), allow_pickle=False) as cache:
        targets = cache["targets"]
        masks = cache["masks"]
        levels = cache["levels"]
    if targets.shape != (3, 352, 352) or masks.shape != (3, 352, 352):
        raise RuntimeError("Unexpected NAMLab cache shape for " + sid)
    if levels.tolist() != LEVELS or record.get("selected_levels") != LEVELS:
        raise RuntimeError("Unexpected NAMLab levels for " + sid)
    if np.any(masks * np.isin(scr, [1, 2])):
        raise RuntimeError("Auxiliary supervision overlaps scribble for " + sid)

    stats = record["statistics"]
    panels = [
        ("Original image", image),
        ("Original scribble", colorize_scribble(scr)),
    ]
    for i, level in enumerate(LEVELS):
        item = stats[i]
        title = "Level {} + scribble | FG {} | valid {}".format(
            level, item["expanded_foreground"], item["expanded_pixels"])
        panels.append((title, colorize_layer(targets[i], masks[i], scr)))

    tile_w, tile_h, header_h = 270, 300, 48
    canvas = Image.new("RGB", (tile_w * 5, tile_h), (248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    font = load_font(15)
    for index, (label, array) in enumerate(panels):
        x = index * tile_w
        draw.text((x + 8, 8), label, fill=(20, 20, 20), font=font)
        fitted = fit_panel(array, (250, 240))
        px = x + (tile_w - fitted.width) // 2
        py = header_h + (240 - fitted.height) // 2
        canvas.paste(fitted, (px, py))
    canvas.save(destination, quality=95)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--preparation", default=str(DEFAULT_PREP))
    parser.add_argument("--b1", default=str(DEFAULT_B1))
    parser.add_argument("--r1", default=str(DEFAULT_R1))
    parser.add_argument("--output-root", default=str(ROOT / "runs/d1"))
    parser.add_argument("--train-samples", default=",".join(TRAIN_SAMPLES))
    args = parser.parse_args()

    versions = {
        "python": list(sys.version_info[:3]),
        "pysodmetrics": metadata.version("pysodmetrics"),
        "numpy": np.__version__,
        "pillow": metadata.version("Pillow"),
        "opencv": cv2.__version__,
    }
    expected = {"pysodmetrics": "1.6.2", "numpy": "1.24.4", "pillow": "9.5.0", "opencv": "4.8.1"}
    if versions["python"][:2] != [3, 10]:
        raise RuntimeError("Use the recorded Python 3.10 evaluation environment: " + repr(versions))
    for key, value in expected.items():
        if versions[key] != value:
            raise RuntimeError("Evaluation environment mismatch for {}: expected {}, got {}".format(
                key, value, versions[key]))

    data = Path(args.data).resolve(strict=True)
    prep = Path(args.preparation).resolve(strict=True)
    b1_dir = Path(args.b1).resolve(strict=True)
    r1_dir = Path(args.r1).resolve(strict=True)

    test_images = file_map(data / "test/image", ".jpg")
    test_gt = file_map(data / "test/gt", ".png")
    b1_predictions = file_map(b1_dir / "predictions", ".png")
    r1_predictions = file_map(r1_dir / "predictions", ".png")
    if len(test_images) != 600 or not (
        test_images.keys() == test_gt.keys() == b1_predictions.keys() == r1_predictions.keys()
    ):
        raise RuntimeError("Expected exactly 600 matched test images, GT, B1 and R1 predictions")

    b1_info = read_json(b1_dir / "inference.json")
    r1_info = read_json(r1_dir / "inference.json")
    if b1_info.get("state") != "complete" or r1_info.get("state") != "complete":
        raise RuntimeError("An inference run is incomplete")
    if b1_info.get("group") != "B1" or r1_info.get("group") != "R1":
        raise RuntimeError("Expected B1 control and R1 NAMLab inference")
    actual_image_fp = fingerprint(test_images)
    actual_gt_fp = fingerprint(test_gt)
    if b1_info["image_fingerprint"] != actual_image_fp or r1_info["image_fingerprint"] != actual_image_fp:
        raise RuntimeError("Test image fingerprint differs from inference provenance")
    if b1_info["gt_fingerprint"] != actual_gt_fp or r1_info["gt_fingerprint"] != actual_gt_fp:
        raise RuntimeError("Dense GT fingerprint differs from inference provenance")
    if b1_info["prediction_fingerprint"] != fingerprint(b1_predictions):
        raise RuntimeError("B1 prediction fingerprint differs from inference provenance")
    if r1_info["prediction_fingerprint"] != fingerprint(r1_predictions):
        raise RuntimeError("R1 prediction fingerprint differs from inference provenance")

    b1_aggregate = read_json(b1_dir / "metrics.json")
    r1_aggregate = read_json(r1_dir / "metrics.json")
    rows = []
    print("Scoring matched B1/R1 predictions against the same dense test GT...", flush=True)
    for number, sid in enumerate(sorted(test_images), 1):
        truth = read_gray(test_gt[sid])
        truth = np.where(truth > 127, 255, 0).astype(np.uint8)
        b1 = read_gray(b1_predictions[sid])
        r1 = read_gray(r1_predictions[sid])
        if truth.shape != b1.shape or truth.shape != r1.shape:
            raise RuntimeError("Prediction/GT shape mismatch: " + sid)
        b1_f, b1_mae = metric_pair(b1, truth)
        r1_f, r1_mae = metric_pair(r1, truth)
        row = {
            "image_id": sid,
            "b1_mae": b1_mae,
            "r1_mae": r1_mae,
            "delta_mae": r1_mae - b1_mae,
            "b1_f_adaptive": b1_f,
            "r1_f_adaptive": r1_f,
            "delta_f_adaptive": r1_f - b1_f,
        }
        row.update(shape_features(truth))
        rows.append(row)
        if number % 50 == 0 or number == 600:
            print("Scored {}/600".format(number), flush=True)

    groups, selected_ids = choose_cases(rows)
    row_by_id = {row["image_id"]: row for row in rows}

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = output_root / ("visualization_" + stamp + "_" + str(os.getpid()))
    output.mkdir(parents=False, exist_ok=False)
    test_out = output / "test_cases"
    train_out = output / "train_namlab_layers"
    test_out.mkdir()
    train_out.mkdir()

    fields = [
        "image_id", "b1_mae", "r1_mae", "delta_mae",
        "b1_f_adaptive", "r1_f_adaptive", "delta_f_adaptive",
        "mae_degradation_percentile", "f_degradation_percentile",
        "combined_degradation_score", "combined_improvement_score", "neutral_distance",
        "gt_fg_pixels", "gt_fg_ratio", "gt_components_8conn",
        "gt_largest_component_ratio", "gt_largest_bbox_aspect", "gt_largest_compactness",
        "thin_shape_score", "selected_groups",
    ]
    with (output / "per_image_metrics_600.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: r["combined_degradation_score"], reverse=True):
            writer.writerow({key: (";".join(row[key]) if key == "selected_groups" else row.get(key, ""))
                             for key in fields})

    for sid in selected_ids:
        make_test_panel(
            sid, test_images[sid], test_gt[sid], b1_predictions[sid], r1_predictions[sid],
            row_by_id[sid], test_out / (sid + "_B1_vs_R1.png"))

    train_images = file_map(data / "train/image", ".jpg")
    train_scribbles = {p.stem: p for p in (data / "train/scribble").iterdir() if p.is_file()}
    cache_dir = prep / "targets"
    caches = file_map(cache_dir, ".npz")
    records_raw = read_json(prep / "per_image.json")
    records = {item["image_id"]: item for item in records_raw}
    if len(train_images) != 1400 or not (
        train_images.keys() == train_scribbles.keys() == caches.keys() == records.keys()
    ):
        raise RuntimeError("Expected 1400 matched train images, scribbles, target caches and records")

    train_ids = [sid.strip() for sid in args.train_samples.split(",") if sid.strip()]
    contact_panels = []
    train_stats = {}
    for sid in train_ids:
        if sid not in train_images or sid not in train_scribbles or sid not in caches or sid not in records:
            raise RuntimeError("Requested training visualization ID missing: " + sid)
        expected_sha = records[sid]["cache_sha256"]
        actual_sha = sha256(caches[sid])
        if actual_sha != expected_sha:
            raise RuntimeError("NAMLab target cache hash mismatch: " + sid)
        panel = make_train_panel(
            sid, train_images[sid], train_scribbles[sid], caches[sid], records[sid],
            train_out / (sid + "_NAMLab_levels.png"))
        contact_panels.append((sid, panel))
        train_stats[sid] = records[sid]["statistics"]

    if contact_panels:
        width = contact_panels[0][1].width
        row_h = contact_panels[0][1].height + 28
        contact = Image.new("RGB", (width, row_h * len(contact_panels)), (255, 255, 255))
        draw = ImageDraw.Draw(contact)
        font = load_font(15)
        for index, (sid, panel) in enumerate(contact_panels):
            y = index * row_h
            draw.text((8, y + 2), "Training sample " + sid, fill=(20, 20, 20), font=font)
            contact.paste(panel, (0, y + 26))
        contact.save(output / "train_namlab_layers_contact.png", quality=95)

    summary = {
        "state": "complete",
        "created_utc": stamp,
        "repository_commit_at_script_creation": "fd3f46447c03593a7f3384a96c1ab30fbcf6b935",
        "metric_environment": versions,
        "test_count": len(rows),
        "test_image_fingerprint": actual_image_fp,
        "test_gt_fingerprint": actual_gt_fp,
        "b1_prediction_fingerprint": b1_info["prediction_fingerprint"],
        "r1_prediction_fingerprint": r1_info["prediction_fingerprint"],
        "aggregate_b1": b1_aggregate,
        "aggregate_r1": r1_aggregate,
        "aggregate_delta_r1_minus_b1": {
            key: float(r1_aggregate[key] - b1_aggregate[key])
            for key in ("S-measure", "Weighted-F", "Fmax", "Favg", "F-adaptive", "Emax", "Eavg", "E-adaptive", "MAE")
        },
        "selection_groups": groups,
        "selected_test_ids": selected_ids,
        "train_samples": train_ids,
        "train_layer_statistics": train_stats,
        "visualization_policy": {
            "test": "Original + same Dense GT + B1/R1 grayscale predictions + adaptive-threshold FP/FN maps",
            "ranking": "Per-image PySODMetrics 1.6.2 F-adaptive and MAE; positive delta_MAE and negative delta_F are degradation",
            "train": "Original + original scribble + NAMLab levels 15/30/45 with scribble overlaid; expanded valid mask only",
            "dense_training_gt_used": False,
            "model_or_checkpoint_loaded": False,
            "training_or_inference_run": False,
        },
    }
    (output / "analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report = [
        "# D1 visualization analysis",
        "",
        "- Test images: 600",
        "- Selected test cases: {}".format(len(selected_ids)),
        "- Training NAMLab panels: {}".format(len(train_ids)),
        "- B1/R1 predictions and dense test GT were fingerprint-verified.",
        "- No model was loaded; no training or inference was run.",
        "",
        "## Aggregate R1 - B1",
        "",
        "| Metric | B1 | R1 | Delta |",
        "|---|---:|---:|---:|",
    ]
    for key in ("S-measure", "Weighted-F", "Fmax", "Favg", "F-adaptive", "Emax", "Eavg", "E-adaptive", "MAE"):
        report.append("| {} | {:.6f} | {:.6f} | {:+.6f} |".format(
            key, b1_aggregate[key], r1_aggregate[key], r1_aggregate[key] - b1_aggregate[key]))
    report.extend(["", "## Selection groups", ""])
    for group, ids in groups.items():
        report.append("- **{}** ({}): {}".format(group, len(ids), ", ".join(ids)))
    report.extend([
        "",
        "## Reading the panels",
        "",
        "- In test error maps, red = false positive and blue = false negative.",
        "- Test error maps use the prediction's adaptive threshold for visual diagnosis.",
        "- Training layer panels show valid NAMLab-expanded pixels plus the original scribble; gray = ignored/unlabeled.",
        "- The training target panels are not dense GT and must not be evaluated as test GT.",
        "",
    ])
    (output / "README.md").write_text("\n".join(report), encoding="utf-8")

    print("\nVISUALIZATION_COMPLETE")
    print("OUTPUT_DIRECTORY:", output)
    print("TEST_CASES:", len(selected_ids))
    print("TRAIN_LAYER_PANELS:", len(train_ids))
    print("METRICS_CSV:", output / "per_image_metrics_600.csv")
    print("SUMMARY:", output / "analysis_summary.json")
    print("REPORT:", output / "README.md")
    print("TRAIN_CONTACT:", output / "train_namlab_layers_contact.png")


if __name__ == "__main__":
    main()
