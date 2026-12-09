#!/usr/bin/env python3
"""Read frozen NAMLab outputs; append an audited archive on a separate Git branch.

Python >=3.8, numpy, and either Pillow or OpenCV. No model, GPU, GT or MAT input.
Never modifies HEAD, the user's index, or existing experiment directories.
"""
import argparse
import csv
import hashlib
import html
import io
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
import uuid

import numpy as np

VERSION = "20261209-v1"
SAFE_SUFFIXES = {".jpg", ".jpeg", ".png", ".csv", ".json", ".jsonl", ".md", ".txt", ".py", ".sh", ".svg"}
SECRET = re.compile(rb"-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|AKIA[A-Z0-9]{16}|https?://[^\s/]+:[^\s/@]+@")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def write_csv(path, rows):
    with Path(path).open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def git(root, *args, env=None, binary=False, input_data=None):
    e = os.environ.copy()
    e.update({"GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0"})
    if env:
        e.update(env)
    p = subprocess.run(["git", "-C", str(root)] + list(args), env=e,
                       input=input_data, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       timeout=1800 if args and args[0] == "push" else 180)
    if p.returncode:
        raise RuntimeError("git " + " ".join(args[:3]) + ": " + (p.stderr + p.stdout).decode("utf-8", "replace"))
    return p.stdout if binary else p.stdout.decode("utf-8", "replace").strip()


def git_state(root):
    return {"head": git(root, "rev-parse", "HEAD"),
            "branch": git(root, "branch", "--show-current"),
            "staged_sha256": hashlib.sha256(git(root, "diff", "--cached", "--binary", binary=True)).hexdigest(),
            "working_diff_sha256": hashlib.sha256(git(root, "diff", "--binary", binary=True)).hexdigest()}


def check_generated_whitespace(root, out, env):
    # Historical snapshots must remain byte-identical, including their formatting.
    paths = [p.relative_to(root).as_posix() for p in sorted(out.iterdir())
             if p.is_file() and p.name != "source_statistics.csv"]
    git(root, "-c", "core.whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol",
        "diff", "--cached", "--check", "--", *paths, env=env)


def source_files(directory):
    require(directory.is_dir() and not directory.is_symlink(), "Missing or symlinked directory: " + str(directory))
    result = []
    for p in sorted(directory.rglob("*")):
        require(not p.is_symlink(), "Refusing symlink: " + str(p))
        if p.is_file():
            require(p.suffix.lower() in SAFE_SUFFIXES or p.name == ".gitattributes", "Unexpected archive file type: " + str(p))
            require(p.stat().st_size < 20 * 1024 ** 2, "Unexpected large individual file: " + str(p))
            result.append(p)
    return result


def copy_checked(src, dst, sources):
    require(src.is_file() and not src.is_symlink(), "Missing or symlinked source: " + str(src))
    digest = sha(src)
    if src.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        require(not SECRET.search(src.read_bytes()), "Possible credential in " + str(src))
    dst.parent.mkdir(parents=True, exist_ok=True)
    require(not dst.exists(), "Refusing overwrite: " + str(dst))
    shutil.copyfile(str(src), str(dst))
    require(sha(dst) == digest, "Copy hash mismatch: " + str(src))
    sources[str(src)] = digest


def image_info(path):
    try:
        from PIL import Image
        with Image.open(str(path)) as image:
            image.load()
            return image.size
    except ImportError:
        import cv2
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        require(image is not None, "Cannot decode image: " + str(path))
        return image.shape[1], image.shape[0]


def contact_sheet(paths, dest):
    width, height = 1200, 280
    try:
        from PIL import Image
        sheet = Image.new("RGB", (width, height * len(paths)), (245, 245, 245))
        for i, path in enumerate(paths):
            with Image.open(str(path)) as image:
                image = image.convert("RGB")
                image.thumbnail((width, height))
                sheet.paste(image, (0, i * height))
        sheet.save(str(dest), quality=94)
    except ImportError:
        import cv2
        sheet = np.full((height * len(paths), width, 3), 245, dtype=np.uint8)
        for i, path in enumerate(paths):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            require(image is not None, "Cannot decode " + str(path))
            scale = min(width / image.shape[1], height / image.shape[0])
            image = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)))
            sheet[i * height:i * height + image.shape[0], :image.shape[1]] = image
        require(cv2.imwrite(str(dest), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94]), "Contact sheet save failed")


def describe(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0, "mean": None, "p25": None, "median": None, "p75": None}
    return {"n": len(x), "mean": float(x.mean()), "p25": float(np.percentile(x, 25)),
            "median": float(np.median(x)), "p75": float(np.percentile(x, 75))}


def svg_histograms(path, arrays):
    # A standalone vector figure, with the exact bin counts also saved in CSV.
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="850" viewBox="0 0 1200 850">',
             '<rect width="1200" height="850" fill="white"/>',
             '<g font-family="Arial,sans-serif" fill="#202b38">',
             '<text x="45" y="30" font-size="22">NAMLab frozen training supervision: descriptive distributions</text>']
    bins_rows = []
    for k, (title, data, limits) in enumerate(arrays):
        x0, y0 = 75 + (k % 2) * 590, 90 + (k // 2) * 385
        counts, edges = np.histogram(data, bins=20, range=limits)
        top = max(int(counts.max()), 1)
        parts.append('<text x="{}" y="{}" font-size="18">{}</text>'.format(x0, y0 - 20, html.escape(title)))
        parts.append('<path d="M {0} {1} v 250 h 460" fill="none" stroke="#677788"/>'.format(x0, y0))
        parts.append('<text x="{}" y="{}" font-size="13">Count (peak={})</text>'.format(x0, y0 + 15, top))
        for i, count in enumerate(counts):
            bar = 210 * int(count) / top
            parts.append('<rect x="{}" y="{}" width="20" height="{}" fill="#277da8"/>'.format(x0 + i * 23, y0 + 250 - bar, bar))
            bins_rows.append({"metric": title, "bin_left": float(edges[i]), "bin_right": float(edges[i + 1]), "count": int(count)})
        for fraction in (0, 0.25, 0.5, 0.75, 1):
            parts.append('<text x="{}" y="{}" font-size="13">{:.2f}</text>'.format(x0 + fraction * 460 - 10, y0 + 273, limits[0] + fraction * (limits[1] - limits[0])))
        parts.append('<text x="{}" y="{}" font-size="13">{} images; fraction of 352 x 352 grid</text>'.format(x0, y0 + 300, len(data)))
    parts.extend(['</g>', '</svg>'])
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return bins_rows


def analyze(root, out, expected, sources):
    all_dir = root / "runs/namlab_visualization_test1400_20261209"
    old_rec = root / "records/namlab/training_visualization_test1400_20261209"
    prep = root / "runs/preflight_20261204T115718Z_cb898baf"
    csv_path = all_dir / "all_image_statistics.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        old_rows = list(csv.DictReader(f))
    ids = [r["image_id"] for r in old_rows]
    require(len(ids) == expected and len(set(ids)) == expected, "Wrong image count or duplicate CSV IDs")
    require(all(re.fullmatch(r"[A-Za-z0-9_-]+", sid) for sid in ids), "Unsafe image ID")
    panels = {p.stem: p for p in (all_dir / "cases").glob("*.jpg")}
    npzs = {p.stem: p for p in (prep / "targets").glob("*.npz")}
    require(set(ids) == set(panels) == set(npzs), "CSV / image / frozen NPZ ID mismatch")
    old_summary = json.loads((old_rec / "summary.json").read_text(encoding="utf-8"))
    require(old_summary["training_images"] == expected and old_summary.get("uses_dense_gt") is False, "Unexpected original summary")
    copy_checked(csv_path, out / "source_statistics.csv", sources)
    for src in source_files(old_rec):
        copy_checked(src, out / "original_record" / src.relative_to(old_rec), sources)
    rows = []
    pair_rows = []
    for i, original in enumerate(old_rows, 1):
        sid = original["image_id"]
        npz = npzs[sid]
        sources[str(npz)] = sha(npz)
        with np.load(str(npz), allow_pickle=False) as z:
            y, m, levels = z["targets"], z["masks"], z["levels"]
        require(y.shape == m.shape == (3, 352, 352) and levels.shape == (3,), "Invalid frozen array shape")
        require(np.isin(y, [0, 1]).all() and np.isin(m, [0, 1]).all(), "Nonbinary frozen supervision")
        require(np.issubdtype(levels.dtype, np.integer) and (levels > 0).all(), "Invalid saved levels")
        require(not np.any(y[m == 0]), "Target outside valid mask")
        require("-".join(str(int(x)) for x in levels) == original["levels"], "Saved levels differ from original CSV")
        m, y = m.astype(bool), y.astype(bool)
        row = {"image_id": sid, "levels": original["levels"]}
        for k in range(3):
            slot = k + 1
            fg, bg, count = int((m[k] & y[k]).sum()), int((m[k] & ~y[k]).sum()), int(m[k].sum())
            require(count == int(original["mask_L" + str(slot)]), "Mask count differs from original CSV")
            row.update({"mask_L" + str(slot): count, "fg_L" + str(slot): fg, "bg_L" + str(slot): bg})
        require(row["fg_L3"] == int(original["fg_L3"]) and row["bg_L3"] == int(original["bg_L3"]), "L3 class count mismatch")
        require(row["mask_L3"] - row["mask_L1"] == int(original["growth_L3_L1"]), "Coverage delta mismatch")
        require(abs(float(original["fg_ratio_L3"]) - (row["fg_L3"] / row["mask_L3"] if row["mask_L3"] else 0)) < 1e-8, "L3 FG fraction mismatch")
        rows.append(row)
        for a, b in [(0, 1), (1, 2), (0, 2)]:
            both, union = m[a] & m[b], m[a] | m[b]
            overlap, total = int(both.sum()), int(union.sum())
            pair_rows.append({"image_id": sid, "slots": "{}-{}".format(a + 1, b + 1),
                              "intersection_pixels": overlap, "union_pixels": total,
                              "mask_jaccard": overlap / total if total else "",
                              "label_conflict_pixels": int((both & (y[a] != y[b])).sum())})
        src = panels[sid]
        require(image_info(src) == (1760, 410), "Unexpected five-panel dimensions: " + sid)
        copy_checked(src, out / "all_cases" / src.name, sources)
        if i % 100 == 0 or i == expected:
            print("Aggregated and archived {}/{}".format(i, expected), flush=True)
    actual_distribution = dict(Counter(r["levels"] for r in rows))
    recorded_distribution = {"-".join(re.findall(r"\d+", k)): v for k, v in old_summary["level_distribution"].items()}
    require(actual_distribution == recorded_distribution, "Level histogram differs from source summary")
    write_csv(out / "per_image_statistics.csv", rows)
    write_csv(out / "pairwise_statistics.csv", pair_rows)
    area = 352 * 352
    summary = {"images": len(rows), "grid": [352, 352], "level_distribution": actual_distribution,
               "uses_dense_gt": False, "model_loaded": False, "new_training_performed": False, "slots": {}, "pairs": {}}
    for k in range(1, 4):
        counts = np.array([r["mask_L" + str(k)] for r in rows])
        fg = np.array([r["fg_L" + str(k)] for r in rows])
        bg = np.array([r["bg_L" + str(k)] for r in rows])
        summary["slots"][str(k)] = {"coverage_fraction": describe(counts / area),
            "mask_pixels": int(counts.sum()), "fg_pixels": int(fg.sum()), "bg_pixels": int(bg.sum()),
            "empty_images": int((counts == 0).sum()), "zero_fg_images": int((fg == 0).sum()),
            "zero_bg_images": int((bg == 0).sum()),
            "fg_share_micro": float(fg.sum() / counts.sum()) if counts.sum() else None,
            "fg_share_macro_nonempty": describe(fg[counts > 0] / counts[counts > 0])}
    delta = np.array([r["mask_L3"] - r["mask_L1"] for r in rows])
    summary["L3_minus_L1"] = {"pixels": describe(delta), "increased": int((delta > 0).sum()),
                                 "unchanged": int((delta == 0).sum()), "decreased": int((delta < 0).sum())}
    for pair in ["1-2", "2-3", "1-3"]:
        subset = [r for r in pair_rows if r["slots"] == pair]
        summary["pairs"][pair] = {"jaccard_nonempty": describe([r["mask_jaccard"] for r in subset if r["mask_jaccard"] != ""]),
            "empty_union_images": sum(r["union_pixels"] == 0 for r in subset),
            "label_conflict_pixels": sum(r["label_conflict_pixels"] for r in subset),
            "overlap_pixels": sum(r["intersection_pixels"] for r in subset)}
    ordered = sorted(rows, key=lambda r: (r["mask_L3"], r["image_id"]))
    nshow = min(12, len(rows))
    reps = [ordered[int((k + 0.5) * len(rows) / nshow)] for k in range(nshow)]
    picked = {r["image_id"] for r in reps}
    random_rows = random.Random(20261209).sample(sorted([r for r in rows if r["image_id"] not in picked], key=lambda r: r["image_id"]), min(12, len(rows) - len(picked)))
    selected = []
    for group, group_rows in [("coverage_strata", reps), ("fixed_random", random_rows)]:
        dests = []
        for r in group_rows:
            dest = out / "representatives" / group / (r["image_id"] + ".jpg")
            copy_checked(panels[r["image_id"]], dest, sources)
            dests.append(dest)
            selected.append(dict(r, selection=group, selection_note="12 equal-count L3 coverage strata centers" if group == "coverage_strata" else "seed 20261209; excludes coverage selections"))
        if dests:
            contact_sheet(dests, out / (group + "_contact_sheet.jpg"))
    write_csv(out / "selected_cases.csv", selected)
    plot_rows = svg_histograms(out / "coverage_distributions.svg", [
        ("Slot 1 coverage", [r["mask_L1"] / area for r in rows], (0, 1)),
        ("Slot 2 coverage", [r["mask_L2"] / area for r in rows], (0, 1)),
        ("Slot 3 coverage", [r["mask_L3"] / area for r in rows], (0, 1)),
        ("Slot 3 minus slot 1 coverage", delta / area, (-1, 1))])
    write_csv(out / "histogram_bins.csv", plot_rows)
    write_json(out / "summary.json", summary)
    return summary


def report(out, summary, source_state, relative):
    lines = ["# NAMLab 训练监督可视化汇总分析", "", "本报告由现有 1,400 张训练图像五联图及其冻结 NPZ 计算生成。没有调查特殊样本成因，没有重新生成 NAMLab 区域、修改模型或执行训练。", "",
             "## 数据与统计口径", "", "S-EOR train；352×352 网格。mask=1 表示原始涂鸦以外新增的有效辅助监督；target=1/0 在 mask 内分别表示 FG/BG。mask 外 target=0 不代表背景标签。原始观察涂鸦在展示时重绘，因此图上着色面积不能直接当作新增监督面积。", "",
             "slot 1/2/3 表示每图保存的三个候选层位置；具体层号见 CSV 及五联图标题。层级数量驱动的四分位选层与本报告按覆盖率抽取代表图是不同步骤。它不保证不同图像的区域空间尺度一致。", "",
             "实际层号分布：`" + json.dumps(summary["level_distribution"], ensure_ascii=False) + "`。没有强行把所有图像改为 15/30/45。", "",
             "## 全体统计", "", "|候选位置|平均新增覆盖率|覆盖率中位数|覆盖率 P25–P75|FG 占有效像素比例（micro）|空 mask 图数|", "|---|---:|---:|---:|---:|---:|"]
    for k, s in summary["slots"].items():
        c = s["coverage_fraction"]
        fg_share = "未定义" if s["fg_share_micro"] is None else "{:.3%}".format(s["fg_share_micro"])
        lines.append("|{}|{:.3%}|{:.3%}|{:.3%}–{:.3%}|{}|{}|".format(k, c["mean"], c["median"], c["p25"], c["p75"], fg_share, s["empty_images"]))
    d = summary["L3_minus_L1"]
    lines.extend(["", "由 slot 1 到 slot 3，覆盖率增加/不变/减少的图数分别为 {}/{}/{}。面积差不能单独证明严格集合包含、层级嵌套或监督质量改善。".format(d["increased"], d["unchanged"], d["decreased"]), "",
                  "|位置对|mask Jaccard 均值（非空并集）|空并集图数|重叠监督像素数|其中 FG/BG 标签冲突像素数|", "|---|---:|---:|---:|---:|"])
    for pair, s in summary["pairs"].items():
        value = s["jaccard_nonempty"]["mean"]
        lines.append("|{}|{}|{}|{}|{}|".format(pair, "未定义" if value is None else "{:.6f}".format(value), s["empty_union_images"], s["overlap_pixels"], s["label_conflict_pixels"]))
    lines.extend(["", "Jaccard/标签冲突仅描述已选三层的监督重合关系；不能证明完整 MAT 层级严格嵌套，也不能把非重合部分自动称为有益互补。空并集的 Jaccard 未定义，未按 0 或 1 混入均值。空 mask 的 FG 比例同样未混入宏平均；micro 使用全部有效像素总数作分母。", "",
                  "## 代表案例与阅读方式", "", "新增 12 个等样本量覆盖区间的中心案例及最多 12 个固定随机案例；选择完全基于数值及固定种子，不按视觉效果挑图，也没有专门抽取异常样本。selected_cases.csv 保存 ID、实际层号和选择理由。它们用于定性阅读；类别或失败现象频率应使用全体统计，不能用这些少量案例估计。", "",
                  "![覆盖率分层案例](coverage_strata_contact_sheet.jpg)", "", "![固定随机案例](fixed_random_contact_sheet.jpg)", "",
                  "每图依次为 Original / Original Scribble / 三个实际层号。FG 红、BG 绿、未知区域保留原图，原始涂鸦重绘。完整 1,400 张原尺寸五联图见 all_cases/，原来精选记录原样保存在 original_record/。本自动报告未给出人工看图结论；边界、细长结构连续性及扩张正确性仍需逐图审阅。", "",
                  "## 可以支持和不能支持的结论", "", "这些统计可以描述新增监督的覆盖、类别占比、候选位置的重合及变化。若较高覆盖主要来自 BG，只能描述该数据中的监督构成；不能据此断定背景泄漏、损失主导或训练改进。边界偏移、误扩张、目标连续性与标签准确度需要独立参照，不能由覆盖率推断。", "",
                  "本分析不读取训练 dense GT，因此不报告伪标签准确率、IoU、召回率或 GT 质量；不计算模型预测指标。冻结准备记录中的 training_started=false 只对应当时的离线准备阶段，不表示整个项目后来没有训练。", "",
                  "## 既有 B1/R1 测试评价的关系", "", "若现场存在 records/namlab/visual_analysis_test600_20261209，则已原样快照到 prior_test600/，其 README/ANALYSIS/summary 与逐图诊断保持分离。训练与测试 split 不按相同编号混拼。旧报告的阈值诊断、官方 PySODMetrics 评价和本次监督统计采用不同口径，不能互相替代。", "",
                  "前序对话曾报告 R1 的前景召回增加同时背景 FPR 增加；本次没有重新计算或验证该模型结果。监督分布与该现象可能相关，但不能建立因果解释、跨随机种子显著性或总体性能提升。旧脚本若将骨干写为 VGG16，须以已执行实验配置为准，本次不复用该硬编码假设。", "",
                  "## 可追溯性", "", "源 HEAD：`" + source_state["head"] + "`；源分支：`" + source_state["branch"] + "`。input_manifest.json 保存实际读取输入的 SHA256；manifest.sha256 保存归档所有其他文件的 SHA256。integrity.json 记录 ID、解码、计数、复制及输入不变性核验。现有训练输出保持原样。", ""])
    (out / "ANALYSIS.md").write_text("\n".join(lines), encoding="utf-8")
    readme = """# NAMLab 训练可视化归档

仅分析既有产物，未重训或重新生成区域。详见 [ANALYSIS.md](ANALYSIS.md)。

- all_cases/：完整逐图五联图，按原始字节复制。
- original_record/：既有精选图与说明的原样快照。
- representatives/ 和两张 contact sheet：覆盖分层抽样及固定随机抽样。
- summary.json、per_image_statistics.csv、pairwise_statistics.csv：全量网格统计。
- coverage_distributions.svg、histogram_bins.csv：可导出的定量图及精确分箱数。
- scripts/、preparation_records/、prior_test600/：本次及既有相关脚本/记录（后者现场存在时复制）。
- input_manifest.json、manifest.sha256、integrity.json、git_before.json：来源和完整性证据。

检查全部归档字节（从仓库根目录）：

```bash
cd %s
sha256sum -c manifest.sha256
```

提交通过临时 Git 索引创建，父提交为源 HEAD；只新增本目录，原工作区分支和暂存区均保留。使用 --push 时推送至单独的 results/ 分支，不强推现有分支。提交哈希及远程核验回执保存在 runs/ 下另一个新文件，并显示在终端；该回执不自称已经包含在它所描述的提交中。
""" % relative
    (out / "README.md").write_text(readme, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--expect-images", type=int, default=1400)
    parser.add_argument("--remote", default="personal")
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    require(Path(git(root, "rev-parse", "--show-toplevel")).resolve() == root, "Run at repository root")
    before = git_state(root)
    remote = git(root, "remote", "get-url", "--push", args.remote)
    require(bool(re.fullmatch(r"(?:https://github\.com/|git@(?:github\.com|github-sbanet):)sanwiches/SBA-Net(?:\.git)?/?", remote)), "Remote must be sanwiches/SBA-Net without embedded credentials")
    print("SOURCE_HEAD:", before["head"], "BRANCH:", before["branch"], "REMOTE:", remote, flush=True)
    print(git(root, "status", "--short", "--untracked-files=normal"), flush=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    relative = "records/namlab/training_visualization_analysis_" + stamp
    out = root / relative
    out.mkdir(parents=True, exist_ok=False)
    sources = {}
    try:
        (out / ".gitattributes").write_bytes(b"* -text -filter\n")
        write_json(out / "git_before.json", before)
        summary = analyze(root, out, args.expect_images, sources)
        prep = root / "runs/preflight_20261204T115718Z_cb898baf"
        for name in ("config.json", "summary.json", "status.json"):
            if (prep / name).is_file():
                copy_checked(prep / name, out / "preparation_records" / name, sources)
        script_paths = [Path(__file__).resolve(), root / "tools/namlab/visualize_training_targets_20261209.py",
                        root / "tools/namlab/check_region_inputs.py", root / "namlab/region_targets.py",
                        root / "namlab/data.py", root / "namlab/losses.py"]
        for src in script_paths:
            require(src.is_file(), "Required script missing: " + str(src))
            copy_checked(src, out / "scripts" / src.name, sources)
        for name in ("evaluate_pair_20261209.py", "score_pair_20261209.py", "analyze_four_20261209_v1.py"):
            src = root / "tools/namlab" / name
            if src.is_file():
                copy_checked(src, out / "scripts" / name, sources)
        prior = root / "records/namlab/visual_analysis_test600_20261209"
        if prior.is_dir():
            for src in source_files(prior):
                copy_checked(src, out / "prior_test600" / src.relative_to(prior), sources)
        official = root / "records/namlab/evaluation_test600_20261209"
        if official.is_dir():
            for src in source_files(official):
                copy_checked(src, out / "prior_evaluation600" / src.relative_to(official), sources)
        report(out, summary, before, relative)
        require(git_state(root) == before, "Tracked working tree or real staged changes changed")
        for src, digest in sources.items():
            require(sha(src) == digest, "Input changed during analysis: " + src)
        write_json(out / "input_manifest.json", [{"path": p, "sha256": digest} for p, digest in sorted(sources.items())])
        write_json(out / "integrity.json", {"state": "passed", "images": args.expect_images,
            "csv_npz_panel_ids_equal": True, "binary_arrays_valid": True, "source_csv_counts_equal_npz": True,
            "all_panels_decoded": True, "copied_bytes_verified": True, "all_read_inputs_unchanged": True,
            "tracked_working_tree_and_staging_unchanged": True, "dense_gt_used": False,
            "full_hierarchy_nesting_checked": False, "human_visual_review_performed": False})
        files = source_files(out)
        require(sum(p.stat().st_size for p in files) < 512 * 1024 ** 2, "Archive exceeds 512 MiB")
        with (out / "manifest.sha256").open("x", encoding="utf-8", newline="\n") as f:
            for p in files:
                f.write(sha(p) + "  " + p.relative_to(out).as_posix() + "\n")
        for p in files:
            require(not SECRET.search(p.read_bytes()) if p.suffix.lower() not in {".jpg", ".png", ".jpeg"} else True, "Credential scan failed")
        branch = "results/namlab_training_visualization_" + stamp
        with tempfile.TemporaryDirectory(prefix="namlab_archive_index_") as temporary:
            env = {"GIT_INDEX_FILE": str(Path(temporary) / "index")}
            git(root, "read-tree", before["head"], env=env)
            git(root, "add", "--", relative, env=env)
            check_generated_whitespace(root, out, env)
            changed = git(root, "diff", "--cached", "--name-only", "-z", before["head"], env=env, binary=True).decode("utf-8").split("\0")
            expected_paths = {p.relative_to(root).as_posix() for p in files + [out / "manifest.sha256"]}
            require(set(filter(None, changed)) == expected_paths, "Staged path allowlist mismatch")
            git(root, "var", "GIT_AUTHOR_IDENT")
            tree = git(root, "write-tree", env=env)
            commit = git(root, "commit-tree", tree, "-p", before["head"], "-m", "Archive frozen NAMLab training visualizations and aggregate analysis " + stamp, env=env)
        git(root, "update-ref", "refs/heads/" + branch, commit, "0" * len(commit))
        require(git_state(root) == before, "Original HEAD/index/working files changed")
        receipt_path = root / ("runs/namlab_visualization_archive_receipt_" + stamp + ".json")
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt = {"archive": relative, "commit": commit, "remote": args.remote, "branch": branch, "remote_verified": False}
        print("ARCHIVE_DIRECTORY:", relative, "\nCOMMIT_SHA:", commit, flush=True)
        retry = "git push {} {}:refs/heads/{}".format(args.remote, commit, branch)
        print("PUSH_COMMAND:", retry, flush=True)
        if args.push:
            try:
                require(not git(root, "ls-remote", "--heads", args.remote, "refs/heads/" + branch), "Result branch already exists")
                print(git(root, "push", args.remote, commit + ":refs/heads/" + branch), flush=True)
                remote_line = git(root, "ls-remote", "--heads", args.remote, "refs/heads/" + branch)
                require(remote_line.split()[0] == commit, "Remote HEAD verification failed")
                receipt["remote_verified"] = True
                receipt["url"] = "https://github.com/sanwiches/SBA-Net/tree/" + branch + "/" + relative
            except Exception:
                write_json(receipt_path, receipt)
                print("Push unverified; local commit is preserved. Retry:\n" + retry, flush=True)
                raise
        write_json(receipt_path, receipt)
        require(git_state(root) == before, "Original git state changed")
        print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)
        print("RECEIPT:", receipt_path, flush=True)
    except Exception:
        print("Stopped. Existing outputs untouched; partial NEW archive retained:", out, file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
