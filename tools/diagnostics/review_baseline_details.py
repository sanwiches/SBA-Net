#!/usr/bin/env python3
"""Audit a detail packet against its source diagnostic records and summarize PNGs."""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path, PurePosixPath
import zipfile
import numpy as np


def csv_rows(payload):
    return list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))


def dump_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--previous-csv", type=Path, default=Path("docs/visualization/20261204/data/per_image_diagnostics.csv"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.packet.read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = z.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate ZIP entries")
        for info in z.infolist():
            rel = PurePosixPath(info.filename)
            if rel.is_absolute() or ".." in rel.parts or "\\" in info.filename:
                raise ValueError("Unsafe ZIP path")
            target = args.out.joinpath(*rel.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = z.read(info)
            if target.exists() and target.read_bytes() != payload:
                raise ValueError("Existing extraction differs: " + info.filename)
            target.write_bytes(payload)
        subset = csv_rows(z.read("per_image_subset.csv"))
        metadata = json.loads(z.read("details_manifest.json"))
    all_records = {r["id"]: r for r in csv_rows(args.previous_csv.read_bytes())}
    ids = metadata["selected_overview_cases"] + metadata["additional_high_mae_followup"]
    if len(ids) != len(set(ids)) or [r["id"] for r in subset] != ids:
        raise ValueError("ID order/uniqueness mismatch")
    spec = importlib.util.spec_from_file_location("baseline_visualizer", Path(__file__).resolve().with_name("visualize_baseline.py"))
    v = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    metrics, thresholds, inputs = [], [], []
    for record in subset:
        sid = record["id"]
        if record != all_records[sid]:
            raise ValueError("Subset CSV differs from prior 600-image record: " + sid)
        folder = args.out / "inputs" / sid
        paths = {}
        for key in ("image", "gt", "prediction"):
            matches = list(folder.glob(key + ".*"))
            if len(matches) != 1:
                raise ValueError("Missing or ambiguous input: " + sid + " " + key)
            paths[key] = matches[0]
            sha = hashlib.sha256(matches[0].read_bytes()).hexdigest()
            if sha != record[key + "_sha256"]:
                raise ValueError("Input hash mismatch: " + sid + " " + key)
            inputs.append({"id": sid, "kind": key, "sha256": sha, "bytes": matches[0].stat().st_size})
        _, gt, pred, _ = v.load_sample(paths)
        measured = v.measure(gt, pred, .5)
        for key, value in measured.items():
            old = record[key]
            if value is None:
                if old != "":
                    raise ValueError("Missing metric mismatch: " + sid + " " + key)
            elif abs(float(old) - value) > 1e-12:
                raise ValueError("Recomputed metric mismatch: " + sid + " " + key)
        foreground, background = pred[gt], pred[~gt]
        probability = pred.astype(float) / 255
        spread = int(pred.max()) - int(pred.min())
        normalized = (probability - probability.min()) / (probability.max() - probability.min()) if spread else probability
        row = {"id": sid, **measured,
               "pred_min_u8": int(pred.min()), "pred_max_u8": int(pred.max()),
               "fg_max_u8": int(foreground.max()) if foreground.size else None,
               "fg_mean_u8": float(foreground.mean()) if foreground.size else None,
               "fg_p95_u8": float(np.quantile(foreground, .95)) if foreground.size else None,
               "bg_mean_u8": float(background.mean()) if background.size else None,
               "fp_at_09": int(np.count_nonzero((probability >= .9) & ~gt)),
               "gt_fraction_below_01": float(np.mean(foreground.astype(float) / 255 < .1)) if foreground.size else None,
               "mae_minmax_diagnostic": float(np.mean(np.abs(normalized - gt)))}
        metrics.append(row)
        for threshold in (.1, .2, .3, .5, .7):
            threshold_metrics = {k[:-4] if k.endswith("_050") else k: value
                                 for k, value in v.measure(gt, pred, threshold).items()}
            thresholds.append({"id": sid, "threshold": threshold, **threshold_metrics})
        print("已核验 " + sid + ": max=" + str(row["pred_max_u8"]) + ", fg_max=" + str(row["fg_max_u8"]) + ", IoU=" + str(row["iou_050"]), flush=True)
    report = {"packet_sha256": hashlib.sha256(raw).hexdigest(), "packet_bytes": len(raw),
              "baseline_commit": metadata["baseline_commit"], "case_count": len(ids),
              "verified_input_count": len(inputs), "verified_inputs": inputs,
              "all_source_hashes_match": True, "all_subset_rows_match_prior_csv": True,
              "all_recomputed_diagnostics_match_at_1e_12": True,
              "threshold_policy": "Exploratory fixed thresholds on saved PNGs; no per-case optimal threshold selected for reporting.",
              "metric_scope": "23 selected cases, not the 600-image aggregate or a new official evaluation."}
    (args.out / "detail_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    dump_csv(args.out / "detail_case_metrics.csv", metrics)
    dump_csv(args.out / "detail_threshold_diagnostics.csv", thresholds)
    print("AUDIT:", json.dumps({k: value for k, value in report.items() if k != "verified_inputs"}, ensure_ascii=False))
    print("CASE_METRICS:", json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
