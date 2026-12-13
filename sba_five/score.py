"""Score saved uint8 masks on CPU using the established PySODMetrics definitions."""
import argparse
import csv
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    args = p.parse_args()
    import cv2
    import numpy as np
    import py_sod_metrics as sod
    run = Path(args.run)
    config = json.loads((run/"resolved.json").read_text())["config"]
    truth = Path(config["dataset_root"])/"test/gt"
    mapping = {f.stem: f for f in truth.glob("*.png")}
    predictions = {f.stem: f for f in (run/"predictions").glob("*.png")}
    if len(mapping) != 600 or mapping.keys() != predictions.keys():
        raise ValueError("Prediction/GT IDs differ from test600")
    f, wf, s, e, mae = sod.Fmeasure(), sod.WeightedFmeasure(), sod.Smeasure(), sod.Emeasure(), sod.MAE()
    rows = []
    for sid in sorted(mapping):
        pred = cv2.imread(str(predictions[sid]), cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(str(mapping[sid]), cv2.IMREAD_GRAYSCALE)
        if pred is None or gt is None or pred.shape != gt.shape:
            raise ValueError("Invalid saved mask: " + sid)
        for metric in (f, wf, s, e, mae):
            metric.step(pred=pred, gt=gt)
        fg, binary = gt > 128, pred >= 128
        tp, fp, fn = int((fg & binary).sum()), int((~fg & binary).sum()), int((fg & ~binary).sum())
        ratio = float(fg.mean())
        group = "empty" if not fg.any() else "small" if ratio <= .01 else "medium" if ratio <= .10 else "large"
        rows.append({"id": sid, "group": group, "fg_ratio": ratio, "TP": tp, "FP": fp, "FN": fn,
                     "iou": tp/max(tp+fp+fn,1), "recall": tp/max(tp+fn,1)})
    fm, em = f.get_results()["fm"], e.get_results()["em"]
    summary = {"S-measure": float(s.get_results()["sm"]), "Weighted-F": float(wf.get_results()["wfm"]),
        "Fmax": float(fm["curve"].max()), "Favg": float(fm["curve"].mean()), "F-adaptive": float(fm["adp"]),
        "Emax": float(em["curve"].max()), "Eavg": float(em["curve"].mean()), "E-adaptive": float(em["adp"]),
        "MAE": float(mae.get_results()["mae"])}
    groups = {}
    for group in ("empty", "small", "medium", "large"):
        sample = [r for r in rows if r["group"] == group]
        groups[group] = {"count": len(sample), "mean_iou": float(np.mean([r["iou"] for r in sample])) if sample else None,
            "low_recall_count": sum(r["recall"] < .5 for r in sample),
            "FP_pixels": sum(r["FP"] for r in sample)}
    (run/"metrics.json").write_text(json.dumps({"metrics": summary, "area_groups": groups},indent=2))
    with (run/"test600.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
