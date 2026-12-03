#!/usr/bin/env python3
"""Export selected panels and exact source images for full-resolution review."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile

SELECTED = "1927 0387 1856 1771 1012 0947 0825 1919 0249 0738 0820 1039 0015 0388 1935 0739 1863 0434".split()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--review-dir", type=Path, default=Path("/home/data2/XintongHu/SBA-Net/results/baseline_visualization_20261204_gtfix"))
    p.add_argument("--visualizer", type=Path, default=Path("/tmp/visualize_sbanet_baseline.py"))
    p.add_argument("--ids", nargs="+", default=SELECTED)
    args = p.parse_args()
    root = args.review_dir
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    with (root / "per_image_diagnostics.csv").open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    by_id = {r["id"]: r for r in records}
    # The overview selection omits some high-MAE failures. Include five for follow-up.
    selected = list(dict.fromkeys(args.ids))
    extra = [r["id"] for r in sorted(records, key=lambda r: (-float(r["mae_saved"]), r["id"])) if r["id"] not in selected][:5]
    ids = selected + extra
    spec = importlib.util.spec_from_file_location("baseline_visualizer", args.visualizer)
    visualizer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(visualizer)
    maps = {"image": visualizer.file_map(Path(manifest["images_dir"])),
            "gt": visualizer.file_map(Path(manifest["gt_dir"])),
            "prediction": visualizer.file_map(Path(manifest["predictions_dir"]))}
    output = root / "detail_review"
    if output.exists():
        raise ValueError("输出目录已存在，不覆盖: " + str(output))
    (output / "panels").mkdir(parents=True)
    files = []
    for i, sid in enumerate(ids, 1):
        row = by_id[sid]
        paths = {k: m[sid] for k, m in maps.items()}
        inputs = output / "inputs" / sid
        inputs.mkdir(parents=True)
        for name, path in paths.items():
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != row[name + "_sha256"]:
                raise ValueError("输入文件与原诊断记录不同，停止导出: " + sid + " " + name)
            destination = inputs / (name + path.suffix.lower())
            destination.write_bytes(payload)
            files.append(destination)
        plot_row = {k: (None if row[k] == "" else float(row[k])) for k in ("iou_050", "recall_050", "mae_saved")}
        plot_row["id"] = sid
        panel = output / "panels" / (sid + ".png")
        visualizer.panel(paths, plot_row, panel, float(manifest["threshold"]))
        files.append(panel)
        print("已导出 " + str(i) + "/" + str(len(ids)) + ": " + sid, flush=True)
    details = {"selected_overview_cases": selected, "additional_high_mae_followup": extra,
               "baseline_commit": manifest["baseline_commit"], "source_manifest": manifest,
               "visualizer_sha256": hashlib.sha256(args.visualizer.read_bytes()).hexdigest(),
               "note": "原图、原 GT、原预测按诊断 CSV 的 SHA256 核验，面板重新渲染；尚未作新的模型推理。"}
    details_path = output / "details_manifest.json"
    details_path.write_text(json.dumps(details, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    files.append(details_path)
    csv_path = output / "per_image_subset.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(by_id[sid] for sid in ids)
    files.append(csv_path)
    zip_path = root / "detail_review_packet.zip"
    if zip_path.exists():
        raise ValueError("ZIP 已存在，不覆盖: " + str(zip_path))
    with zipfile.ZipFile(zip_path, "x", zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.write(path, path.relative_to(output).as_posix())
    print("完成: " + str(zip_path), flush=True)
    print("压缩包大小: " + format(zip_path.stat().st_size / 1048576, ".2f") + " MiB", flush=True)


if __name__ == "__main__":
    main()
