import sys, json, csv, shutil
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from namlab.region_targets import decode_scribble

DATA = Path(
    "/home/data2/XintongHu/SBA-Net/datasets/"
    "SBA-Net_S-EOR/inspection_extracted_v1/S-EOR"
)
PREP = ROOT / "runs/preflight_20261204T115718Z_cb898baf"

ALL_OUT = ROOT / "runs/namlab_visualization_test1400_20261209"
REC_OUT = ROOT / "records/namlab/training_visualization_test1400_20261209"

SIZE = 352
QUALITY = 90

if ALL_OUT.exists() or REC_OUT.exists():
    raise RuntimeError(
        "Output directory already exists. "
        "Do not overwrite existing experiment records."
    )

def files(directory):
    return {
        p.stem: p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in
        {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    }

def resize_map(x):
    return cv2.resize(
        x.astype(np.uint8),
        (SIZE, SIZE),
        interpolation=cv2.INTER_NEAREST
    )

def overlay(base, target, mask, obs_target, obs_valid):
    color = base.copy()

    fg = (mask == 1) & (target == 1)
    bg = (mask == 1) & (target == 0)

    color[fg] = (0, 0, 255)
    color[bg] = (0, 255, 0)

    shown = cv2.addWeighted(base, 0.5, color, 0.5, 0)

    # 始终重新绘制原始观察涂鸦
    shown[(obs_valid == 1) & (obs_target == 1)] = (0, 0, 255)
    shown[(obs_valid == 1) & (obs_target == 0)] = (0, 255, 0)

    return shown

def make_panel(sid, image, obs_target, obs_valid,
               targets, masks, levels):

    panels = [image.copy()]

    panels.append(
        overlay(image, obs_target, obs_valid,
                obs_target, obs_valid)
    )

    for i in range(3):
        panels.append(
            overlay(
                image,
                targets[i],
                masks[i],
                obs_target,
                obs_valid
            )
        )

    titles = [
        "Original",
        "Original Scribble",
        f"Level {levels[0]}",
        f"Level {levels[1]}",
        f"Level {levels[2]}"
    ]

    header = 58
    canvas = np.full(
        (SIZE + header, SIZE * 5, 3),
        245, dtype=np.uint8
    )

    for i, (panel, title) in enumerate(zip(panels, titles)):
        x = i * SIZE
        canvas[header:, x:x+SIZE] = panel
        cv2.putText(
            canvas, title, (x+8, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52, (0, 0, 0), 1, cv2.LINE_AA
        )

    cv2.putText(
        canvas,
        f"Image {sid} | FG: Red | BG: Green | Unknown: Original",
        (8, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48, (0, 0, 0), 1, cv2.LINE_AA
    )

    return canvas

def main():
    image_map = files(DATA / "train/image")
    scribble_map = files(DATA / "train/scribble")
    npz_map = {
        p.stem: p for p in (PREP / "targets").glob("*.npz")
    }

    ids = set(image_map)

    if ids != set(scribble_map) or ids != set(npz_map):
        raise RuntimeError("Training file ID mismatch")

    ALL_OUT.mkdir(parents=True)
    (ALL_OUT / "cases").mkdir()
    REC_OUT.mkdir(parents=True)
    (REC_OUT / "cases").mkdir()

    rows = []
    level_counter = Counter()

    print("Generating 1400 training visualizations...", flush=True)

    for i, sid in enumerate(sorted(ids), 1):

        image = cv2.imread(
            str(image_map[sid]), cv2.IMREAD_COLOR
        )
        scribble = cv2.imread(
            str(scribble_map[sid]), cv2.IMREAD_COLOR
        )

        if image is None or scribble is None:
            raise RuntimeError("Image read failed: " + sid)

        target, valid = decode_scribble(scribble)

        target = np.asarray(target).squeeze()
        valid = np.asarray(valid).squeeze()

        if target.shape != image.shape[:2]:
            raise RuntimeError("Scribble target size mismatch: " + sid)

        if valid.shape != image.shape[:2]:
            raise RuntimeError("Scribble valid size mismatch: " + sid)

        obs_target = resize_map(target > 0)
        obs_valid = resize_map(valid > 0)

        image = cv2.resize(
            image, (SIZE, SIZE),
            interpolation=cv2.INTER_LINEAR
        )

        with np.load(npz_map[sid], allow_pickle=False) as z:
            targets = (z["targets"] > 0).astype(np.uint8)
            masks = (z["masks"] > 0).astype(np.uint8)
            levels = [int(x) for x in z["levels"]]

        if targets.shape != (3, SIZE, SIZE):
            raise RuntimeError("Invalid target shape: " + sid)

        if masks.shape != (3, SIZE, SIZE):
            raise RuntimeError("Invalid mask shape: " + sid)

        if len(levels) != 3:
            raise RuntimeError("Invalid levels: " + sid)

        if np.any(masks * obs_valid[None]):
            raise RuntimeError("Scribble overlap detected: " + sid)

        level_counter[tuple(levels)] += 1

        mask_pixels = [
            int(masks[k].sum()) for k in range(3)
        ]

        fg_pixels = [
            int(((targets[k] == 1) & (masks[k] == 1)).sum())
            for k in range(3)
        ]

        bg_pixels = [
            int(((targets[k] == 0) & (masks[k] == 1)).sum())
            for k in range(3)
        ]

        panel = make_panel(
            sid, image, obs_target, obs_valid,
            targets, masks, levels
        )

        out = ALL_OUT / "cases" / (sid + ".jpg")

        if not cv2.imwrite(
            str(out), panel,
            [cv2.IMWRITE_JPEG_QUALITY, QUALITY]
        ):
            raise RuntimeError("Image save failed: " + sid)

        rows.append({
            "image_id": sid,
            "levels": "-".join(map(str, levels)),
            "mask_L1": mask_pixels[0],
            "mask_L2": mask_pixels[1],
            "mask_L3": mask_pixels[2],
            "fg_L3": fg_pixels[2],
            "bg_L3": bg_pixels[2],
            "growth_L3_L1": mask_pixels[2] - mask_pixels[0],
            "fg_ratio_L3": (
                fg_pixels[2] / mask_pixels[2]
                if mask_pixels[2] else 0
            )
        })

        if i % 100 == 0 or i == len(ids):
            print(f"Processed {i}/{len(ids)}", flush=True)

    # 保存1400张图的统计信息
    with open(ALL_OUT / "all_image_statistics.csv",
              "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # 自动选择具有代表性的12张图
    selected = {}

    def add(row, reason):
        sid = row["image_id"]
        if sid not in selected and len(selected) < 12:
            selected[sid] = reason
        elif sid in selected:
            selected[sid] += "; " + reason

    # 特别保留层级较少的样本
    for r in rows:
        if r["levels"] != "15-30-45":
            add(r, "Non-standard available levels")

    metrics = [
        ("mask_L3", "Minimum fine-level coverage"),
        ("mask_L3", "Maximum fine-level coverage"),
        ("fg_L3", "Minimum foreground expansion"),
        ("fg_L3", "Maximum foreground expansion"),
        ("bg_L3", "Minimum background expansion"),
        ("bg_L3", "Maximum background expansion"),
        ("growth_L3_L1", "Minimum level growth"),
        ("growth_L3_L1", "Maximum level growth")
    ]

    for key, reason in metrics:
        if len(selected) >= 12:
            break
        candidates = sorted(rows, key=lambda r: r[key])
        if "Maximum" in reason:
            candidates.reverse()
        add(candidates[0], reason)

    # 用分布中的代表样本补齐
    ordered = sorted(rows, key=lambda r: r["mask_L3"])

    for q in (0.25, 0.50, 0.75):
        if len(selected) >= 12:
            break
        add(ordered[int(q * (len(ordered)-1))],
            f"Coverage quantile {q}")

    for r in sorted(rows, key=lambda r: r["image_id"]):
        if len(selected) >= 12:
            break
        add(r, "Additional representative sample")

    selected_rows = []

    for sid, reason in selected.items():
        src = ALL_OUT / "cases" / (sid + ".jpg")
        dst = REC_OUT / "cases" / (sid + "_five_panel.jpg")
        shutil.copy2(src, dst)

        row = next(r for r in rows if r["image_id"] == sid)
        selected_rows.append({
            **row,
            "selection_reason": reason
        })

    with open(REC_OUT / "selected_cases.csv",
              "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=selected_rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(selected_rows)

    # 制作2列×6行总览图
    panel_h = SIZE + 58
    panel_w = SIZE * 5

    sheet = np.full(
        (6 * panel_h, 2 * panel_w, 3),
        245, dtype=np.uint8
    )

    for i, sid in enumerate(selected):
        panel = cv2.imread(
            str(REC_OUT / "cases" / (sid + "_five_panel.jpg"))
        )
        y = (i // 2) * panel_h
        x = (i % 2) * panel_w
        sheet[y:y+panel_h, x:x+panel_w] = panel

    cv2.imwrite(
        str(REC_OUT / "contact_sheet_12cases.jpg"),
        sheet,
        [cv2.IMWRITE_JPEG_QUALITY, 92]
    )

    summary = {
        "training_images": len(rows),
        "selected_visualizations": len(selected),
        "level_distribution": {
            str(k): v for k, v in level_counter.items()
        },
        "all_cases_directory": str(ALL_OUT / "cases"),
        "selected_cases_directory": str(REC_OUT / "cases"),
        "uses_dense_gt": False
    }

    with open(REC_OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with open(REC_OUT / "README.md", "w") as f:
        f.write("""# NAMLab Training Supervision Visualization

Date: 2026-12-09

- Dataset: S-EOR training split.
- Images: 1400.
- Source: original image, original scribble and frozen NAMLab NPZ.
- Three actual selected levels are displayed per image.
- FG is red, BG is green, unknown pixels retain the original image.
- Original scribbles are repainted on every expansion panel.
- Dense GT is not used in this visualization.
- All 1400 panels are retained under the corresponding runs directory.
- 12 representative cases are retained in this record directory.
""")

    print("\n========== COMPLETE ==========")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nSelected IDs:", list(selected.keys()))

if __name__ == "__main__":
    main()
