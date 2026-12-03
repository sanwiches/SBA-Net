#!/usr/bin/env python3
"""Summarize an uploaded visualization packet without reevaluating the model."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np


def stats(values):
    a = np.array([float(x) for x in values if x is not None and x != ""], dtype=float)
    if not len(a):
        return {"n": 0}
    return {"n": len(a), "mean": float(a.mean()), "median": float(np.median(a)),
            "q10": float(np.quantile(a, .1)), "q25": float(np.quantile(a, .25)),
            "q75": float(np.quantile(a, .75)), "q90": float(np.quantile(a, .9)),
            "min": float(a.min()), "max": float(a.max())}


def summarize(rows):
    positives = [r for r in rows if r["gt_pixels"] > 0]
    sums = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "tn")}
    tp, fp, fn = (sums[k] for k in ("tp", "fp", "fn"))
    groups = {}
    for label, subset in {
        "gt_empty": [r for r in rows if r["gt_pixels"] == 0],
        "gt_small_le_1pct": [r for r in positives if r["gt_fraction"] <= .01],
        "gt_1_to_10pct": [r for r in positives if .01 < r["gt_fraction"] <= .1],
        "gt_above_10pct": [r for r in positives if r["gt_fraction"] > .1],
    }.items():
        groups[label] = {"n": len(subset), **{k: stats([r[k] for r in subset]) for k in ("mae_saved", "iou_050", "precision_050", "recall_050", "fp_rate_050")},
                         "zero_tp": sum(r["tp"] == 0 for r in subset),
                         "recall_lt_05": sum(r["recall_050"] is not None and r["recall_050"] < .5 for r in subset)}
    return {"count": len(rows), "positive_gt_count": len(positives),
            "metrics": {k: stats([r[k] for r in rows]) for k in ("mae_saved", "iou_050", "precision_050", "recall_050", "fp_rate_050", "fn_rate_050", "gt_fraction")},
            "counts": {"positive_zero_tp": sum(r["tp"] == 0 for r in positives),
                       "positive_recall_lt_01": sum(r["recall_050"] < .1 for r in positives),
                       "positive_recall_lt_05": sum(r["recall_050"] < .5 for r in positives),
                       "positive_iou_ge_08": sum(r["iou_050"] >= .8 for r in positives),
                       "positive_iou_lt_05": sum(r["iou_050"] < .5 for r in positives),
                       "precision_lt_05": sum(r["precision_050"] is not None and r["precision_050"] < .5 for r in rows),
                       "fpr_gt_05": sum(r["fp_rate_050"] is not None and r["fp_rate_050"] > .05 for r in rows)},
            "pixel_totals": sums,
            "pixel_pooled": {"iou": tp / (tp + fp + fn), "precision": tp / (tp + fp), "recall": tp / (tp + fn)},
            "groups": groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    packet = args.packet.read_bytes()
    required = {"overview_random12.jpg", "overview_candidates.jpg", "per_image_diagnostics.csv", "candidate_samples.csv", "manifest.json", "READ_ME_FIRST.txt"}
    args.out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(packet)) as z:
        if set(z.namelist()) != required or len(z.namelist()) != len(required):
            raise ValueError("Unexpected packet file list")
        for name in sorted(required):
            data = z.read(name)
            target = args.out / name
            if target.exists() and target.read_bytes() != data:
                raise ValueError("Existing output differs: " + name)
            target.write_bytes(data)
    manifest = json.loads((args.out / "manifest.json").read_text(encoding="utf-8"))
    with (args.out / "per_image_diagnostics.csv").open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    integers = {"height", "width", "gt_pixels", "pred_pixels", "tp", "fp", "fn", "tn", "gt_gray_min", "gt_gray_max", "gt_intermediate_pixels"}
    floats = {"gt_fraction", "mae_saved", "iou_050", "precision_050", "recall_050", "fn_rate_050", "fp_rate_050"}
    rows = [{k: (int(v) if k in integers else (float(v) if v else None) if k in floats else v) for k, v in r.items()} for r in records]
    if len(rows) != 600 or len({r["id"] for r in rows}) != 600 or manifest["count"] != 600:
        raise ValueError("Expected 600 unique diagnostic records")
    for r in rows:
        if r["tp"] + r["fn"] != r["gt_pixels"] or r["tp"] + r["fp"] != r["pred_pixels"]:
            raise ValueError("Confusion counts disagree: " + r["id"])
        if sum(r[k] for k in ("tp", "fp", "fn", "tn")) != r["height"] * r["width"]:
            raise ValueError("Pixel total disagrees: " + r["id"])
    summary = summarize(rows)
    summary["packet_sha256"] = hashlib.sha256(packet).hexdigest()
    summary["baseline_commit"] = manifest["baseline_commit"]
    (args.out / "diagnostic_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.out / "candidate_samples.csv").open(encoding="utf-8-sig", newline="") as f:
        candidates = list(csv.DictReader(f))
    print("MANIFEST:", json.dumps(manifest, ensure_ascii=False))
    print("SUMMARY:", json.dumps(summary, ensure_ascii=False))
    print("CANDIDATES:", json.dumps([{k: r[k] for k in ("id", "candidate_reasons", "gt_fraction", "iou_050", "precision_050", "recall_050", "mae_saved", "fp_rate_050")} for r in candidates], ensure_ascii=False))
    print("RANDOM:", json.dumps([{k: r[k] for k in ("id", "gt_fraction", "iou_050", "precision_050", "recall_050", "mae_saved")} for r in rows if r["id"] in manifest["random_overview_ids"]], ensure_ascii=False))


if __name__ == "__main__":
    main()
