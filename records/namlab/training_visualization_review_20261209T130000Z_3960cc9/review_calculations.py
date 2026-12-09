#!/usr/bin/env python3
"""Recompute descriptive review tables from pinned, already-archived CSV/JSON.

No image generation, model inference, GT loading, hypothesis tests or training.
Usage: python -B review_calculations.py --inputs DIR --out NEW_DIRECTORY
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
from collections import Counter

SOURCE_COMMIT = "3960cc9264aff79b57117c6128bc5af3ab190401"


def require(ok, text):
    if not ok:
        raise ValueError(text)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def stats(values):
    values = [v for v in values if math.isfinite(v)]
    return {"n": len(values), "mean": statistics.mean(values) if values else None,
            "median": statistics.median(values) if values else None}


def signs(values, tolerance=1e-12):
    return {"increased": sum(v > tolerance for v in values), "unchanged": sum(abs(v) <= tolerance for v in values),
            "decreased": sum(v < -tolerance for v in values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inputs = args.inputs.resolve()
    require(not args.out.exists(), "Output directory already exists")
    canonical = {"prior_test600_per_image_diagnostics.csv": "prior_test600/per_image_diagnostics.csv",
                 "prior_evaluation600_comparison.json": "prior_evaluation600/comparison.json"}

    def input_path(name):
        path = inputs / name
        return path if path.is_file() else inputs / canonical.get(name, name)

    train = read_csv(input_path("per_image_statistics.csv"))
    pairs = read_csv(input_path("pairwise_statistics.csv"))
    diagnostic = read_csv(input_path("prior_test600_per_image_diagnostics.csv"))
    summary = json.loads(input_path("summary.json").read_text(encoding="utf-8"))
    comparison = json.loads(input_path("prior_evaluation600_comparison.json").read_text(encoding="utf-8"))
    train_by_id = {r["image_id"]: r for r in train}
    require(len(train) == len(train_by_id) == 1400, "Training ID mismatch")
    require(len(pairs) == 4200 and len({(r["image_id"], r["slots"]) for r in pairs}) == 4200, "Pairwise rows mismatch")
    require(len(diagnostic) == len({r["image_id"] for r in diagnostic}) == 600, "Test ID mismatch")
    area = 352 * 352
    slots = {}
    for k in (1, 2, 3):
        mask = sum(int(r["mask_L" + str(k)]) for r in train)
        fg = sum(int(r["fg_L" + str(k)]) for r in train)
        bg = sum(int(r["bg_L" + str(k)]) for r in train)
        require(mask == fg + bg == summary["slots"][str(k)]["mask_pixels"], "Slot count mismatch")
        require(fg == summary["slots"][str(k)]["fg_pixels"], "FG count mismatch")
        slots[str(k)] = {"mask_pixels": mask, "fg_pixels": fg, "bg_pixels": bg,
                         "mean_grid_coverage": mask / (len(train) * area), "micro_fg_share": fg / mask,
                         "micro_bg_share": bg / mask}
    overlap = {}
    for key in ("1-2", "2-3", "1-3"):
        a, b = map(int, key.split("-"))
        subset = [r for r in pairs if r["slots"] == key]
        require({r["image_id"] for r in subset} == set(train_by_id), "Pair IDs do not match train")
        for r in subset:
            counts = train_by_id[r["image_id"]]
            x, y = int(counts["mask_L" + str(a)]), int(counts["mask_L" + str(b)])
            intersection, union = int(r["intersection_pixels"]), int(r["union_pixels"])
            require(0 <= intersection <= min(x, y) and union == x + y - intersection, "Invalid overlap")
            if union:
                require(abs(float(r["mask_jaccard"]) - intersection / union) < 1e-12, "Jaccard mismatch")
        intersection = sum(int(r["intersection_pixels"]) for r in subset)
        union = sum(int(r["union_pixels"]) for r in subset)
        conflict = sum(int(r["label_conflict_pixels"]) for r in subset)
        overlap[key] = {"overlap_pixels": intersection, "union_pixels": union, "label_conflict_pixels": conflict,
            "micro_jaccard": intersection / union, "b_pixels_already_in_a_fraction": intersection / slots[str(b)]["mask_pixels"],
            "b_pixels_outside_a": slots[str(b)]["mask_pixels"] - intersection,
            "b_pixels_outside_a_fraction": 1 - intersection / slots[str(b)]["mask_pixels"]}
    diagnostics = {}
    for metric in ("mae", "fg_recall", "bg_fpr"):
        entries = []
        for r in diagnostic:
            if metric == "fg_recall" and int(r["fg_pixels"]) == 0:
                continue
            if metric == "bg_fpr" and int(r["bg_pixels"]) == 0:
                continue
            a, b, delta = (float(r[k]) for k in ("B1_" + metric, "R1_" + metric, "delta_" + metric))
            require(all(math.isfinite(v) for v in (a, b, delta)), "Non-finite diagnostic value")
            require(abs((b - a) - delta) < 1e-12, "Diagnostic delta mismatch")
            entries.append((a, b, delta))
        diagnostics[metric] = {"B1": stats([r[0] for r in entries]), "R1": stats([r[1] for r in entries]),
                               "delta_R1_minus_B1": dict(stats([r[2] for r in entries]), **signs([r[2] for r in entries]))}
    size_groups = {"empty_GT": [], "0_to_1pct": [], "1_to_5pct": [], "5_to_20pct": [], "20pct_or_more": []}
    for row in diagnostic:
        fg, bg = int(row["fg_pixels"]), int(row["bg_pixels"])
        fraction = fg / (fg + bg)
        key = "empty_GT" if fg == 0 else ("0_to_1pct" if fraction < 0.01 else ("1_to_5pct" if fraction < 0.05 else ("5_to_20pct" if fraction < 0.2 else "20pct_or_more")))
        size_groups[key].append(row)
    group_rows = []
    for group, subset in size_groups.items():
        delta = [float(r["delta_mae"]) for r in subset]
        means = stats(delta)
        group_rows.append({"GT_foreground_fraction_group": group, "images": len(subset),
            "raw_MAE_delta_mean": means["mean"], "raw_MAE_delta_median": means["median"],
            "MAE_improved_images": sum(v < -1e-12 for v in delta), "MAE_worsened_images": sum(v > 1e-12 for v in delta)})
    metrics_rows = []
    for name in comparison["higher_is_better"] + comparison["lower_is_better"]:
        a, b = comparison["B1"][name], comparison["R1"][name]
        metrics_rows.append({"metric": name, "B1": a, "R1": b, "R1_minus_B1": b - a,
                             "direction": "higher" if name in comparison["higher_is_better"] else "lower"})
    names = ["per_image_statistics.csv", "pairwise_statistics.csv", "prior_test600_per_image_diagnostics.csv",
             "summary.json", "prior_evaluation600_comparison.json"]
    report = {"source_commit": SOURCE_COMMIT, "input_sha256": {n: hashlib.sha256(input_path(n).read_bytes()).hexdigest() for n in names},
              "training_images": 1400, "test_images": 600, "slots": slots, "overlap": overlap,
              "raw_diagnostics": diagnostics, "empty_GT_images": len(size_groups["empty_GT"]),
              "notes": ["Overlap fractions are pooled pixel ratios, not per-image macro Jaccard.",
                        "Diagnostics use unnormalized exported probabilities; distinct from archived PySODMetrics scores.",
                        "Foreground recall excludes 18 images with empty GT; no synthetic zero recall is inserted.",
                        "GT size subgroups are descriptive post-hoc summaries, not validation of a new method.",
                        "No independence across pixels, gradient magnitudes or cross-seed significance is assumed."]}
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "DERIVED_STATISTICS.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    write_csv(args.out / "METRICS_COMPARISON.csv", metrics_rows)
    write_csv(args.out / "TEST_SIZE_GROUPS.csv", group_rows)
    print(json.dumps(report, ensure_ascii=True, indent=2))
    print(json.dumps(group_rows, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
