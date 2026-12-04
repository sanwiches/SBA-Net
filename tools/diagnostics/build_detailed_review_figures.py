"""Create representative figures from audited original pixels and review notes."""
import csv
import argparse
import hashlib
import importlib.util
import json
from collections import deque
from pathlib import Path
import shutil
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, default=ROOT / "复现基线/detail_review_20261204")
parser.add_argument("--docs-root", type=Path, default=ROOT / "docs/visualization/20261204")
args = parser.parse_args()
SOURCE = args.source
DEST = args.docs_root
DATA = DEST / "data"
FIG = DEST / "figures"
PANELS = FIG / "detail_panels"
PANELS.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("v", ROOT / "tools/diagnostics/visualize_baseline.py")
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
with (SOURCE / "per_image_subset.csv").open(encoding="utf-8-sig", newline="") as f:
    source_rows = {r["id"]: r for r in csv.DictReader(f)}
with (SOURCE / "detail_case_metrics.csv").open(encoding="utf-8-sig", newline="") as f:
    detailed = {r["id"]: r for r in csv.DictReader(f)}
with (DATA / "candidate_samples.csv").open(encoding="utf-8-sig", newline="") as f:
    candidate_reasons = {r["id"]: r["candidate_reasons"] for r in csv.DictReader(f)}

CASES = [
    ("1927", "success", "运动场内部草地区域", "规则场地内部整体匹配，原始PNG复核仍仅有少量轮廓误差。"),
    ("0387", "success", "圆形建筑及阴影", "建筑主体被检出，旁侧阴影大多保持背景；作为0388的同类场景对照。"),
    ("1856", "success", "不规则水体状区域", "不规则主体及尖细端部总体匹配；不是所有不规则边界都会失败。"),
    ("0947", "partial_structure", "停机坪六架飞机", "六处飞机主体均有响应；局部细部有漏检和扩张，不能仅用是否检出概括质量。"),
    ("0825", "partial_structure", "弯曲河流", "保留画面上部与中部河道，画面下部细窄河段明显不完整；降至0.1可恢复部分而非全部。"),
    ("0249", "weak_foreground", "宽河道", "整图最大保存灰度仅5，GT区域最大仅3；0.1到0.7均完全漏检。"),
    ("0738", "weak_foreground", "林地内部草地状区域", "低对比度目标整体漏检；GT区域最大保存灰度3，0.1阈值仍无TP。"),
    ("0820", "weak_foreground", "狭窄弯曲水体", "跨画面的狭窄目标整体漏检；整图最大灰度3，不是略低于0.5阈值。"),
    ("1039", "weak_foreground", "左上亮色小区域", "GT286像素全部漏检；GT内最大灰度5，0.1阈值仅增加11个FP，没有检出目标。"),
    ("0015", "shadow_expansion", "飞机及暗色投影区域", "额外预测覆盖目标旁的暗色投影区域，同时翼/尾等局部有漏检；不能据此认定具体模块是原因。"),
    ("0388", "shadow_expansion", "圆形建筑及阴影", "建筑主体几乎完整检出，但阴影及邻近铺装区域被合并进前景；0.9阈值仍有8862个FP。"),
    ("1935", "shape_filling", "U形草地与铺装通道", "草地凹部和两个U形区域之间的铺装通道被填充；0.9阈值仍有43470个FP。"),
    ("0739", "shape_filling", "弯曲河道与内部陆地区域", "将河弯内的陆地区域大块判作前景，同时漏掉部分支路；不是只缺一段边界。"),
    ("1863", "localization_error", "场地边缘三个矩形结构", "GT对应左侧三个矩形结构，预测主要偏向右侧邻近结构；修正首轮停机坪小目标的笼统描述。"),
    ("0434", "empty_gt_control", "无前景林地", "原始预测最大灰度3，0.5阈值为空；IoU、precision、recall继续留空而非填1。"),
    ("0054", "large_area_miss", "海岸线右侧海水区域", "GT覆盖右侧海水，预测仅保留极少水面局部响应；不是小目标误差，GT占53.10%。"),
    ("1973", "large_area_miss", "三片相邻球场", "GT覆盖三片球场，主要响应上方球场的一部分，下面两片大幅遗漏。"),
    ("0192", "wrong_region", "运动场内部及外围跑道", "GT是场地内部，预测更偏外围局部区域，内部大面积漏检；与1927形成场景对照。"),
    ("0061", "large_area_miss", "跨水桥面", "GT覆盖宽桥面，预测几乎为空，仅有零星点状响应；0.1阈值召回仍约0.20%。"),
    ("0060", "shadow_expansion", "桥面及下方阴影", "桥面本体漏检明显，额外响应沿下方暗色投影延伸；属于偏移和误报并存。"),
]
assert len(CASES) == 20 and len({c[0] for c in CASES}) == 20

def paths(sid):
    return {k: next((SOURCE / "inputs" / sid).glob(k + ".*")) for k in ("image", "gt", "prediction")}

def arrays(sid):
    return v.load_sample(paths(sid))[:3]

def font(size):
    for p in ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()

def tiles(sid):
    rgb, gt, pred = arrays(sid)
    err, _ = v.error_images(rgb, gt, pred, .5)
    return [Image.fromarray(a).convert("RGB") for a in (rgb, gt.astype(np.uint8) * 255, pred, err)]

def montage(ids, name, title, cols=2, size=150):
    tilew, tileh = 4 * size, size + 32
    canvas = Image.new("RGB", (tilew * cols, 58 + tileh * ((len(ids) + cols - 1) // cols)), "#171b23")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 5), title, font=font(18), fill="white")
    draw.text((8, 31), "Original | binary GT | saved prediction (fixed scale) | errors at threshold 0.5", font=font(14), fill="#c8d0de")
    for i, sid in enumerate(ids):
        x, y = i % cols * tilew, 58 + i // cols * tileh
        draw.text((x + 5, y + 3), sid + "  IoU=" + (format(float(detailed[sid]["iou_050"]), ".4f") if detailed[sid]["iou_050"] else "NA"), font=font(14), fill="white")
        for j, tile in enumerate(tiles(sid)):
            v.put(canvas, tile, x + j * size, y + 28, size - 4, size - 4, j in (1, 3))
    canvas.save(FIG / name, quality=95)

def components(mask, reference, saved):
    height, width = mask.shape
    pending = set(int(x) for x in np.flatnonzero(mask))
    result = []
    while pending:
        first = min(pending)
        pending.remove(first)
        queue, members = deque([first]), []
        while queue:
            n = queue.popleft()
            members.append(n)
            y, x = divmod(n, width)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if (dx or dy) and 0 <= yy < height and 0 <= xx < width:
                        nxt = yy * width + xx
                        if nxt in pending:
                            pending.remove(nxt)
                            queue.append(nxt)
        yy, xx = np.divmod(np.array(members), width)
        a = saved[yy, xx]
        overlap = int(np.count_nonzero(reference[yy, xx]))
        result.append({"area": len(members), "bbox_xywh": [int(xx.min()), int(yy.min()), int(xx.max() - xx.min() + 1), int(yy.max() - yy.min() + 1)], "overlap_pixels": overlap,
                       "overlap_fraction": overlap / len(members), "max_saved_gray": int(a.max())})
    return sorted(result, key=lambda r: (-r["area"], r["bbox_xywh"]))

def crop_view(sid, bbox, name):
    rgb, gt, pred = arrays(sid)
    errors, _ = v.error_images(rgb, gt, pred, .5)
    x, y, width, height = bbox
    images = [Image.fromarray(a).convert("RGB").crop((x, y, x + width, y + height))
              for a in (rgb, gt.astype(np.uint8) * 255, pred, (pred >= 128).astype(np.uint8) * 255, errors)]
    scale = 2
    cellw, cellh = width * scale, height * scale
    canvas = Image.new("RGB", (5 * cellw, 62 + cellh), "#171b23")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 4), sid + " native crop xywh=" + str(bbox) + "; shown at 2x nearest-neighbor", font=font(16), fill="white")
    for i, (title, image) in enumerate(zip(("Original", "GT", "Saved prediction", "Binary >= 0.5", "Error map"), images)):
        draw.text((i * cellw + 4, 34), title, font=font(14), fill="white")
        canvas.paste(image.resize((cellw, cellh), v.RESAMPLE.NEAREST), (i * cellw, 62))
    canvas.save(FIG / name)
    return {"id": sid, "bbox_xywh": bbox, "scale": scale, "interpolation": "nearest", "path": "figures/" + name}

for name in ("detail_audit.json", "detail_case_metrics.csv", "detail_threshold_diagnostics.csv", "details_manifest.json", "per_image_subset.csv"):
    shutil.copyfile(SOURCE / name, DATA / name)
inventory = []
for rank, (sid, group, scene, observation) in enumerate(CASES, 1):
    shutil.copyfile(SOURCE / "panels" / (sid + ".png"), PANELS / (sid + ".png"))
    row = {"rank": rank, "id": sid, "review_group": group, "scene_description": scene,
           "source_selection": candidate_reasons.get(sid, "additional_high_mae_followup" if sid in {"0054", "1973", "0192", "0061", "0060"} else "random_overview_seed_20261204"),
           "review_status": "original_inputs_verified_and_visually_reviewed", "observation": observation,
           "source_figure": "figures/detail_panels/" + sid + ".png", "baseline_commit": "ef0a10717683a2781c04c575b3ef1fd894b10829",
           **{k: value for k, value in source_rows[sid].items() if k != "id"},
           **{k: value for k, value in detailed[sid].items() if k not in source_rows[sid] and k != "id"}}
    inventory.append(row)
with (DEST / "representative_samples.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(inventory[0]))
    writer.writeheader()
    writer.writerows(inventory)
montage([c[0] for c in CASES], "selected20_detail_overview.jpg", "20 representative cases from verified original files", cols=2, size=140)
montage(["0387", "0388", "0061", "0060"], "detail_shadow_and_bridge_comparison.jpg", "Different failures: shadow expansion and missing bridge deck", size=180)
montage(["0054", "1973", "0192", "0061", "0249", "0738"], "detail_large_area_misses.jpg", "Large-area failures confirmed from original predictions", size=150)

component_data = {}
for sid in ("0947", "0825", "1863", "1919"):
    _, gt, pred = arrays(sid)
    component_data[sid] = {"gt_components_8_connected": components(gt, pred >= 128, pred),
                           "prediction_components_8_connected": components(pred >= 128, gt, pred)}
(DATA / "detail_components.json").write_text(json.dumps(component_data, indent=2) + "\n", encoding="utf-8")
crop_specs = []
box = component_data["0947"]["gt_components_8_connected"][0]["bbox_xywh"]
rgb, _, _ = arrays("0947")
x0, y0 = max(0, box[0] - 12), max(0, box[1] - 12)
x1, y1 = min(rgb.shape[1], box[0] + box[2] + 12), min(rgb.shape[0], box[1] + box[3] + 12)
crop_specs.append(crop_view("0947", [x0, y0, x1 - x0, y1 - y0], "detail_crop_aircraft_0947.png"))
_, gt, _ = arrays("0825")
yy, xx = np.where(gt & (np.arange(gt.shape[0])[:, None] >= int(gt.shape[0] * .75)))
x0, y0 = max(0, int(xx.min()) - 10), max(0, int(yy.min()) - 10)
x1, y1 = min(gt.shape[1], int(xx.max()) + 11), min(gt.shape[0], int(yy.max()) + 11)
crop_specs.append(crop_view("0825", [x0, y0, x1 - x0, y1 - y0], "detail_crop_river_0825.png"))
crop_specs.append(crop_view("1863", [0, 0, 220, 150], "detail_crop_localization_1863.png"))
audit = json.loads((DATA / "detail_audit.json").read_text(encoding="utf-8"))
report = {"review_date": "2026-12-04", "baseline_commit": audit["baseline_commit"],
          "detail_packet_sha256": audit["packet_sha256"], "detail_packet_bytes": audit["packet_bytes"],
          "verified_input_count": audit["verified_input_count"], "visually_reviewed_case_count": 23,
          "selected_case_count": 20, "selected_case_ids": [c[0] for c in CASES],
          "reviewed_supplementary_cases": ["1771", "1012", "1919"],
          "selection_note": "Initial 18 supplemented by five high-MAE cases; omit three overlapping references from the final 20, retain all 23 diagnostics.",
          "native_crops": crop_specs, "metric_scope": "23-case audit; 600-image metrics and baseline source unchanged.",
          "artifacts": {}}
for path in [DEST / "representative_samples.csv", *DATA.glob("detail*"), DATA / "per_image_subset.csv", *PANELS.glob("*.png"), *FIG.glob("detail_*"), FIG / "selected20_detail_overview.jpg"]:
    if path.is_file():
        report["artifacts"][path.relative_to(DEST).as_posix()] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
(DEST / "detail_review_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("Selected:", report["selected_case_ids"])
print("Crops:", crop_specs)
for sid, item in component_data.items():
    print("Components", sid, "GT:", [(c["area"], round(c["overlap_fraction"], 5)) for c in item["gt_components_8_connected"]], "Pred:", [(c["area"], c["overlap_pixels"]) for c in item["prediction_components_8_connected"]])
print("Manifest artifacts:", len(report["artifacts"]))
