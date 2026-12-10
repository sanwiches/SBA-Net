#!/usr/bin/env python3
"""Inspect saved SBA-Net test predictions; no inference, training, or Git writes."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import zipfile
from datetime import datetime, timezone
from collections import Counter

try:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
except ImportError as exc:
    raise SystemExit("缺少 numpy 或 Pillow。请使用已有 sbanet_repro 环境中的 Python 运行。") from exc

BASELINE = "ef0a10717683a2781c04c575b3ef1fd894b10829"
RUN = "sbanet_s_eor_normfix_tf030_20261203_061450/train_20261203_065536_retry"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
RESAMPLE = getattr(Image, "Resampling", Image)


def say(message):
    print(message, flush=True)


def file_map(directory):
    if not directory.is_dir():
        raise ValueError("目录不存在: " + str(directory))
    result = {}
    for p in sorted(directory.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES:
            if p.stem in result:
                raise ValueError("重复样本 ID: " + p.stem + "，目录: " + str(directory))
            result[p.stem] = p
    return result


def load_sample(paths):
    payload = {k: p.read_bytes() for k, p in paths.items()}
    images = {k: Image.open(io.BytesIO(b)) for k, b in payload.items()}
    if len({im.size for im in images.values()}) != 1:
        raise ValueError("图像/GT/预测尺寸不同，不做静默缩放: " + str({k: im.size for k, im in images.items()}))
    rgb = np.array(images["image"].convert("RGB"))
    # Match the evaluator actually run on 2026-12-03: Pillow L, then >127.
    # RGB channels need not match; palette indices are not class labels here.
    gt_gray = np.asarray(images["gt"].convert("L"))
    pred = np.asarray(images["prediction"])
    if pred.ndim == 3 and pred.shape[2] in (3, 4) and np.all(pred[..., 0] == pred[..., 1]) and np.all(pred[..., 0] == pred[..., 2]):
        pred = pred[..., 0]
    if pred.ndim != 2 or pred.dtype != np.uint8:
        raise ValueError("prediction 必须是 8 位灰度图（可接受三个相同通道），实际: " + str(pred.shape) + " " + str(pred.dtype))
    hashes = {k + "_sha256": hashlib.sha256(b).hexdigest() for k, b in payload.items()}
    hashes.update(gt_source_mode=images["gt"].mode,
                  gt_gray_min=int(gt_gray.min()), gt_gray_max=int(gt_gray.max()),
                  gt_intermediate_pixels=int(np.count_nonzero((gt_gray > 0) & (gt_gray < 255))))
    return rgb, gt_gray > 127, pred, hashes


def measure(gt, pred_u8, threshold):
    probability = pred_u8.astype(np.float64) / 255.0
    pred = probability >= threshold
    tp, fp, fn = (int(np.count_nonzero(m)) for m in (pred & gt, pred & ~gt, ~pred & gt))
    foreground, predicted, total = int(gt.sum()), int(pred.sum()), int(gt.size)
    union, background = tp + fp + fn, total - foreground
    return {"height": gt.shape[0], "width": gt.shape[1], "gt_pixels": foreground,
            "pred_pixels": predicted, "gt_fraction": foreground / total,
            "mae_saved": float(np.mean(np.abs(probability - gt))),
            "iou_050": tp / union if union else None,
            "precision_050": tp / predicted if predicted else None,
            "recall_050": tp / foreground if foreground else None,
            "fn_rate_050": fn / foreground if foreground else None,
            "fp_rate_050": fp / background if background else None,
            "tp": tp, "fp": fp, "fn": fn, "tn": total - tp - fp - fn}


def font(size=16):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def error_images(rgb, gt, pred_u8, threshold):
    pred = pred_u8.astype(np.float64) / 255 >= threshold
    errors = np.zeros_like(rgb)
    errors[pred & gt] = (0, 190, 90)
    errors[pred & ~gt] = (235, 45, 45)
    errors[~pred & gt] = (45, 110, 255)
    overlay = rgb.copy()
    wrong = pred != gt
    overlay[wrong] = (0.4 * rgb[wrong] + 0.6 * errors[wrong]).astype(np.uint8)
    return errors, overlay


def put(canvas, image, x, y, width, height, nearest=False):
    scale = min(width / image.width, height / image.height)
    image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                         RESAMPLE.NEAREST if nearest else RESAMPLE.BILINEAR)
    canvas.paste(image, (x + (width - image.width) // 2, y + (height - image.height) // 2))


def number(value):
    return "NA" if value is None else format(value, ".4f")


def panel(paths, row, output, threshold):
    rgb, gt, pred, _ = load_sample(paths)
    err, overlay = error_images(rgb, gt, pred, threshold)
    binary = (pred.astype(np.float64) / 255 >= threshold).astype(np.uint8) * 255
    tiles = [("Original", Image.fromarray(rgb), False), ("GT", Image.fromarray(gt.astype(np.uint8) * 255), True),
             ("Saved prediction (0..255)", Image.fromarray(pred), False),
             ("Binary prediction >= " + str(threshold), Image.fromarray(binary), True),
             ("Green TP / Red FP / Blue FN", Image.fromarray(err), True),
             ("Errors over original", Image.fromarray(overlay), False)]
    canvas = Image.new("RGB", (960, 634), "#171b23")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 5), row["id"] + "  IoU=" + number(row["iou_050"]) + "  Recall=" + number(row["recall_050"]) + "  MAE(saved)=" + number(row["mae_saved"]), font=font(17), fill="white")
    draw.text((10, 28), "Fixed grayscale scale; red=false positive, blue=false negative. Black in error map=true negative.", font=font(13), fill="#c7cdd8")
    for i, (title, image, nearest) in enumerate(tiles):
        x, y = i % 3 * 320, 58 + i // 3 * 286
        draw.text((x + 6, y), title, font=font(15), fill="white")
        put(canvas, image.convert("RGB"), x + 4, y + 24, 312, 256, nearest)
    canvas.save(output)


def contact(ids, maps, rows, output, threshold):
    if not ids:
        return
    width, height, cols = 480, 166, 3
    canvas = Image.new("RGB", (width * cols, 34 + ((len(ids) + cols - 1) // cols) * height), "#171b23")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), "Original | GT | Saved prediction | Error map (green TP, red FP, blue FN)", font=font(17), fill="white")
    for i, sid in enumerate(ids):
        rgb, gt, pred, _ = load_sample({k: v[sid] for k, v in maps.items()})
        err, _ = error_images(rgb, gt, pred, threshold)
        x, y = i % cols * width, 34 + i // cols * height
        draw.text((x + 5, y + 3), sid + "  IoU=" + number(rows[sid]["iou_050"]) + "  Recall=" + number(rows[sid]["recall_050"]), font=font(14), fill="white")
        for j, image in enumerate((Image.fromarray(rgb), Image.fromarray(gt.astype(np.uint8) * 255), Image.fromarray(pred), Image.fromarray(err))):
            put(canvas, image.convert("RGB"), x + j * 120 + 2, y + 26, 116, 132, j in (1, 3))
    canvas.save(output, quality=93)


def choose(rows, seed):
    candidates = {}
    def add(group, items):
        for row in items:
            candidates.setdefault(row["id"], []).append(group)
    positive = [r for r in rows if r["gt_pixels"] > 0]
    ranked = sorted(positive, key=lambda r: (r["iou_050"], r["id"]))
    add("high_iou", list(reversed(ranked))[:4])
    mid = max(0, len(ranked) // 2 - 2)
    add("middle_iou", ranked[mid:mid + 4])
    add("high_fn_rate", sorted([r for r in positive if r["fn"]], key=lambda r: (-r["fn_rate_050"], r["id"]))[:4])
    add("high_fp_rate", sorted([r for r in rows if r["fp"] and r["fp_rate_050"] is not None], key=lambda r: (-r["fp_rate_050"], r["id"]))[:4])
    add("small_target", sorted([r for r in positive if r["gt_fraction"] <= .01], key=lambda r: (-r["fn_rate_050"], r["id"]))[:4])
    empty = sorted([r for r in rows if not r["gt_pixels"]], key=lambda r: (r["fp"], r["id"]))
    add("empty_gt", empty[:2] + empty[-2:])
    add("random_reference", random.Random(seed).sample(rows, min(6, len(rows))))
    return candidates


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path("/home/data2/XintongHu/SBA-Net"))
    p.add_argument("--images", type=Path)
    p.add_argument("--gt", type=Path)
    p.add_argument("--preds", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--expected", type=int, default=600)
    p.add_argument("--seed", type=int, default=20261204)
    args = p.parse_args()
    threshold = .5
    say("[1/4] 检查 600 张测试输入。仅读取已保存预测，不使用 GPU。")
    say("GT 读取与正式评价一致: Pillow convert('L')，再按灰度 >127 二值化。")
    repo = args.repo.resolve()
    data = repo / "datasets/SBA-Net_S-EOR/inspection_extracted_v1/S-EOR"
    if not args.images and not args.gt and not (data / "test/image").is_dir():
        alternatives = [repo / "datasets/weak_downloads_20261119/SBA-Net_S-EOR/inspection_extracted_v1/S-EOR",
                        repo / "datasets/S-EOR", repo / "datasets/inspection_extracted_v1/S-EOR"]
        matches = [d for d in alternatives if (d / "test/image").is_dir() and (d / "test/gt").is_dir()]
        if len(matches) == 1:
            data = matches[0]
        elif len(matches) > 1:
            raise ValueError("找到多份 S-EOR 测试数据，请用 --images 和 --gt 明确指定。")
    image_dir = args.images or data / "test/image"
    gt_dir = args.gt or data / "test/gt"
    pred_dir = args.preds or repo / "results" / RUN / "evaluation_test600_20261203/predictions"
    say("原图目录: " + str(image_dir))
    say("GT 目录: " + str(gt_dir))
    say("预测目录: " + str(pred_dir))
    maps = {"image": file_map(image_dir), "gt": file_map(gt_dir), "prediction": file_map(pred_dir)}
    for name, mapping in maps.items():
        say(name + ": " + str(len(mapping)))
    ids = sorted(maps["image"])
    if len(ids) != args.expected or any(set(mapping) != set(ids) for mapping in maps.values()):
        raise ValueError("数量或 ID 集合不一致，停止生成。请检查 --images、--gt、--preds。")
    out = args.out or repo / "results/baseline_visualization_20261204"
    if out.exists():
        raise ValueError("输出目录已存在，不覆盖旧结果。请用 --out 指定一个新目录: " + str(out))
    out.mkdir(parents=True)
    (out / "candidate_panels").mkdir()
    rows = []
    say("[2/4] 逐图检查尺寸、转换 GT，并计算固定阈值诊断统计。")
    for i, sid in enumerate(ids, 1):
        paths = {k: v[sid] for k, v in maps.items()}
        try:
            _, gt, pred, hashes = load_sample(paths)
        except ValueError as exc:
            raise ValueError(sid + ": " + str(exc)) from exc
        rows.append({"id": sid, **measure(gt, pred, threshold), **hashes})
        if i % 50 == 0 or i == len(ids):
            say("已分析 " + str(i) + "/" + str(len(ids)))
    write_csv(out / "per_image_diagnostics.csv", rows)
    chosen = choose(rows, args.seed)
    row_map = {r["id"]: r for r in rows}
    candidate_rows = [{"id": sid, "candidate_reasons": ";".join(groups), "review_status": "pending", "final_category": "", "visual_observation": "", **{k: v for k, v in row_map[sid].items() if k != "id"}} for sid, groups in chosen.items()]
    write_csv(out / "candidate_samples.csv", candidate_rows)
    say("[3/4] 生成 " + str(len(chosen)) + " 份候选六联图和两张总览图。")
    for sid in chosen:
        panel({k: v[sid] for k, v in maps.items()}, row_map[sid], out / "candidate_panels" / (sid + ".png"), threshold)
    random_ids = random.Random(args.seed).sample(ids, min(12, len(ids)))
    contact(random_ids, maps, row_map, out / "overview_random12.jpg", threshold)
    contact(list(chosen), maps, row_map, out / "overview_candidates.jpg", threshold)
    metadata = {"created_utc": datetime.now(timezone.utc).isoformat(), "baseline_commit": BASELINE,
                "reported_training_run": RUN, "images_dir": str(image_dir), "gt_dir": str(gt_dir),
                "predictions_dir": str(pred_dir), "count": len(rows), "threshold": threshold, "seed": args.seed,
                "prediction_policy": "8-bit saved grayscale divided by 255; no per-image min-max normalization; no resizing",
                "gt_policy": "Pillow Image.convert('L'), then gray >127; matches the user's executed 2026-12-03 evaluator",
                "gt_source_mode_counts": dict(Counter(r["gt_source_mode"] for r in rows)),
                "metric_scope": "Diagnostic MAE/IoU/precision/recall only; does not recalculate official S/F/E/weighted-F metrics",
                "candidate_policy": "4 high-IoU, 4 middle-IoU, up to 4 high-FN, up to 4 high-FP, up to 4 small-target, up to 4 empty-GT, 6 random; deduplicated",
                "random_overview_ids": random_ids, "candidate_ids": list(chosen),
                "review_status": "候选结果待人工查看；尚未形成对真实结果的分析结论"}
    (out / "manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    notes = """先查看 overview_random12.jpg，再查看 overview_candidates.jpg。
候选六联图位于 candidate_panels/。红色=背景误报，蓝色=前景漏检，绿色=正确前景，错误图黑色=正确背景。
预测始终采用保存灰度的 0..255 范围，不逐图拉伸；二值阈值固定为 0.5。
GT 按实际正式评价代码读取：Pillow 转 L 灰度，再按 >127 二值化；兼容通道不完全相同的 RGB 和调色板文件，不修改原 GT。
per_image_diagnostics.csv 的 MAE 为保存值/255 下的诊断统计，不冒充原正式评价协议结果。
若 GT 和预测均为空，IoU 留空；GT 为空时 recall 留空，不人为填成满分。
candidate_samples.csv 只是自动候选；小目标比例 <=1%，细长目标、断裂和复杂背景须人工看图确认。
最终选择应包含成功、一般和失败案例，并保留 ID、自动筛选理由和人工观察，不能只展示最好案例。
请将 review_packet.zip 或两张总览图与两个 CSV 发回对话，下一步人工挑选约 12–20 个代表案例并写分析。
训练集旧 CAM/边界拼图不属于这里的测试预测结果。本工具没有重新训练、推理或更改已有数据。
"""
    (out / "READ_ME_FIRST.txt").write_text(notes, encoding="utf-8")
    say("[4/4] 打包用于讨论的总览图、CSV 和输入记录。")
    with zipfile.ZipFile(out / "review_packet.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("overview_random12.jpg", "overview_candidates.jpg", "per_image_diagnostics.csv", "candidate_samples.csv", "manifest.json", "READ_ME_FIRST.txt"):
            z.write(out / name, name)
    say("完成。输出目录: " + str(out))
    say("请先发回: " + str(out / "review_packet.zip"))
    say("候选图是筛选材料；尚未自动发表任何分析结论。")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        print("可视化未完成: " + str(exc), file=sys.stderr, flush=True)
        sys.exit(1)

