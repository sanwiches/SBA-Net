#!/usr/bin/env python3
"""Archive the live SBA-Net working tree without changing its HEAD or index.

Python 3.8+ and Git are sufficient; PyTorch is not imported and training is not run.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import stat
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

BRANCH = "repro/s-eor-paper-corrected-baseline-20261203"
RUN = "sbanet_s_eor_normfix_tf030_20261203_061450/train_20261203_065536_retry"
DOC = "docs/reproduction/20261203"
METRICS = {
    "Images": 600, "S-measure": 0.8639265113805716,
    "Weighted-F": 0.7520514408287561, "Fmax": 0.8199025962508636,
    "Favg": 0.8006565647945225, "F-adaptive": 0.7277036112061857,
    "Emax": 0.9385204198360949, "Eavg": 0.9286532349752463,
    "E-adaptive": 0.8894648530491062, "MAE": 0.015138125626271638,
}
MODIFICATIONS = """# 当前成功运行版本的修改说明

归档对象是用户确认已经跑通的工作树。对照基点为实际归档时的 HEAD，原始记录为作者提交 `647c1fb`；准确基点和文件哈希见 `archive_manifest.json`。保留实际文件内容，不为了缩小 diff 而改写换行符。

| 文件 | 已有差异证据及修改目的 |
| --- | --- |
| `core/data/data_loader_fetch2.py` | 用文件 ID 建立图像/涂鸦映射，按 `train.txt` 组织样本并检查重复、缺失和多余文件，避免依赖目录遍历顺序；类别标签读取增加类型/数量等检查。类别标签仍须与同一份训练清单对应，数量相等本身不能证明顺序相同。 |
| `core/data/data_loader_fetch4.py` | 图像、涂鸦、边界和灰度图按统一 ID 对齐；训练集使用 `train.txt`，其他目录走排序分支。边界路径改读 `SBANET_BOUNDARY_DIR`，使不同实验能指向自己的标签目录。 |
| `core/data/transform4cv2_fetch1.py`、`transform4cv2_fetch2.py`、`transform4cv2_fetch4.py` | 属于数据预处理/归一化适配。现存验证记录给出实际 mean/std 和首批张量范围；现有对话没有三个文件的完整逐行 diff，因此不推断未证实的插值或通道转换细节。归档同时生成 `source_changes.patch`，可直接查阅这些文件的真实差异。 |
| `core/train/make_cam.py` | 提前检测正类别。无正类别时跳过 CAM 推理，保存空 CAM 及 `is_background=True`；前景图正常生成并保存 CPU 侧类别索引。避免对纯背景样本执行空类别归一化。 |
| `core/train/make_boundary_label.py` | 识别背景标记并生成原图大小的全零边界标签；其余图将非零、非 255 的类别统一为显著前景 1，255 保留为忽略标记，再生成边界监督。此处是显著性二分类适配，不是将 17 类 CAM 网络改成单通道。 |
| `core/train/trainer_SSBANet.py` | 使用 `squeeze(1)` 只移除通道维，保留 batch 维；有效监督像素数下限设为 1，避免空监督除零；对边界 logits 执行 Sigmoid 并截断到 `[1e-4, 1-1e-4]` 后参与对数损失；统计接口传入 `sal_map`，因 `Accuracy` 内部负责 Sigmoid。已有边界、涂鸦、平滑及 LSC 损失组合继续保留。 |
| `model/networks/resnet50_cam.py` | `CAM.train(mode)` 调用父类实现并返回 `self`，恢复模块训练/推理状态的正常传播；继续冻结原先指定的首层参数。这五行差异不代表替换骨干网络。 |

`SSBANet.py` 的已有接口返回 `boundary_out, sal`，其中边界 Sigmoid 概率用于网络内部 ASPP。模型内部使用概率与训练器对返回 logits 做 Sigmoid 是两个不同用途。归档报告会记录现场文件中的 return 语句，便于检查接口是否已被后续实验改变。

## 实验归属与保留范围

这是 SBA-Net 在 S-EOR 上的已运行基线，不包含已经验证的 NAMLab 改进结论。历史命名“论文逻辑修正版”用于识别实验，不意味着所有实现细节已与论文逐项等价。

只在当前其他源码/配置中找不到 `SpatialPath` 引用时，单独排除 `model/backbone/SpatialPath.py`。文件仍保留在原工作目录，另存于本地归档记录；若发现引用则随当前代码一并归档，并在 manifest 中标注。不会因文件名猜测而回退 `resnet50_cam.py`。

数据集、完整预测、checkpoint、缓存、旧备份与误生成的 less 帮助文件不加入新提交。原工作树和已有暂存区保持原样；所有排除项记录于 manifest。上游历史保持可追溯，历史中已经存在的大文件不会因新提交排除而从历史消失。

## 已知边界

CAM/边界脚本的进度显示只保护了取模处，打印表达式仍含 `len(databin)//20`，很小的分片仍可能除零。本次 1400 张流程已有通过记录，归档保留这一原实现。

本次只保存和检查归档操作，没有重新训练或重新计算测试指标。当前源码与旧实验的关联来自用户确认；现在生成的哈希不能反向证明旧实验使用过完全相同的字节。
"""
RESULTS = """# S-EOR 运行与指标记录

实验目录：`results/sbanet_s_eor_normfix_tf030_20261203_061450/train_20261203_065536_retry/`。

2026-12-03 的用户提供记录：1400 张训练图，600 张测试图；主网络训练 80/80 epochs，设备 RTX 3090，耗时约 5.95 小时，最终 checkpoint 为 `80-ckpt.pth`。本次不启动训练。服务器可读文件的存在性、大小与 SHA256 另记于 `run_artifacts.json`；缺失项目明确标记，绝不填造哈希。

| 测试指标 | 600 张结果 |
| --- | ---: |
| S-measure | 0.8639265113805716 |
| Weighted-F | 0.7520514408287561 |
| Fmax | 0.8199025962508636 |
| Favg | 0.8006565647945225 |
| F-adaptive | 0.7277036112061857 |
| Emax | 0.9385204198360949 |
| Eavg | 0.9286532349752463 |
| E-adaptive | 0.8894648530491062 |
| MAE | 0.015138125626271638 |

精确数值抄自此前对话中用户粘贴的服务器 `metrics.json` 输出，原样保存为 `metrics_reported.json`。如果服务器现场文件存在，则另存为 `metrics_server.json`，并比较二者；这不等于重新运行评估。测试 ID、GT 语义和归一化细节未在本次重新核验，不作逐位复现或超过论文的结论。

直接可读的 `final_validation_20261203.txt` 记录：原图/CAM/边界均为 1400，缺失和多余均为 0；51 份背景 CAM，1349 份前景 CAM，异常 CAM 为 0；边界尺寸、非法标签和背景标签错误均为 0；350 个 batch 全部遍历通过。边界像素编码出现 0、50、150、200；200 为忽略值，不是目标类别。

mean=`[0.3627201, 0.39025107, 0.37110543]`，std=`[0.10047031, 0.0910495, 0.08639941]`。batch size=4，输入 `(4,3,352,352)`，图像范围 `[-4.2952,7.2789]`。2 张图无涂鸦监督，没有全零监督 batch，最少有效监督像素 4244。

## 环境与运行入口

保留已有 `docs/migration/20261203_171102/*python.txt` 和 `*requirements.txt`，它们分别记录训练及评价环境，不将两套环境混写成一份未经验证的依赖列表。`archive_manifest.json` 的 Python 版本只表示执行归档的解释器。

已有预处理入口包括 `tools/run_full_prep_s_eor_normfix_tf030.py` 和 `tools/run_boundary_s_eor_tf030.py`。边界标签目录由 `SBANET_BOUNDARY_DIR` 指定。完整训练/推理命令以现存脚本、配置和日志为准；本次没有得到完整启动命令，因此不编造一个宣称已验证的训练命令。归档脚本同时保存可读配置与该 run 的日志尾部。
"""
GUIDE = """# SBA-Net 成功运行版本归档

本目录记录 2026-12-03 的 S-EOR 基线及归档时的工作树快照。训练代码按现场内容保存，原工作目录和暂存区不被改写。

- [修改说明](modifications.md)：逐文件作用与已知限制。
- [运行和指标](results.md)、[原始记录指标](metrics_reported.json)。
- `source_changes.patch`：实际归档内容相对父提交的源码差异。
- `archive_manifest.json`：父提交、分支、逐文件 SHA256、保留/排除依据。
- `run_artifacts.json`：服务器上的指标、配置和权重核验结果。
- `evidence/`：存在时保存验证记录、训练日志尾部与配置。

独立检出该分支可获取当前保存的源码；数据和大权重仍需单独准备。原作者版本保留在父提交历史。此次没有重跑训练与评价，也没有将 NAMLab 或独立骨干实验的收益归入该基线。
"""
SECRET = re.compile(rb"(?:github_pat_[A-Za-z0-9_]{30,}|gh[pousr]_[A-Za-z0-9]{30,}|-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----)")
VALIDATION_RECORD = b'\n========== 1. \xe6\x95\xb0\xe6\x8d\xae\xe9\x9b\x86\xe5\xaf\xb9\xe5\xba\x94\xe5\x85\xb3\xe7\xb3\xbb ==========\n\xe5\x8e\x9f\xe5\x9b\xbe: 1400 \xe7\xbc\xba\xe5\xa4\xb1=0 \xe5\xa4\x9a\xe4\xbd\x99=0\nCAM: 1400 \xe7\xbc\xba\xe5\xa4\xb1=0 \xe5\xa4\x9a\xe4\xbd\x99=0\nBoundary: 1400 \xe7\xbc\xba\xe5\xa4\xb1=0 \xe5\xa4\x9a\xe4\xbd\x99=0\n\xe6\x96\x87\xe4\xbb\xb6\xe5\xaf\xb9\xe5\xba\x94\xe5\x85\xb3\xe7\xb3\xbb\xe6\xa3\x80\xe6\x9f\xa5\xe9\x80\x9a\xe8\xbf\x87\n\n========== 2. CAM\xe5\x86\x85\xe5\xae\xb9\xe6\xa3\x80\xe6\x9f\xa5 ==========\n\xe8\x83\x8c\xe6\x99\xafCAM: 51\n\xe5\x89\x8d\xe6\x99\xafCAM: 1349\nCAM\xe5\xbc\x82\xe5\xb8\xb8\xe6\x95\xb0\xe9\x87\x8f: 0\nCAM\xe5\x86\x85\xe5\xae\xb9\xe6\xa3\x80\xe6\x9f\xa5\xe9\x80\x9a\xe8\xbf\x87\n\n========== 3. Boundary\xe6\xa0\x87\xe7\xad\xbe\xe6\xa3\x80\xe6\x9f\xa5 ==========\n\xe5\xb0\xba\xe5\xaf\xb8\xe9\x94\x99\xe8\xaf\xaf: 0\n\xe9\x9d\x9e\xe6\xb3\x95\xe6\xa0\x87\xe7\xad\xbe: 0\n\xe8\x83\x8c\xe6\x99\xaf\xe6\xa0\x87\xe7\xad\xbe\xe9\x94\x99\xe8\xaf\xaf: 0\n\nBoundary\xe5\x83\x8f\xe7\xb4\xa0\xe5\x88\x86\xe5\xb8\x83:\n\xe6\xa0\x87\xe7\xad\xbe 0: 377,743,040 (99.7365%)\n\xe6\xa0\x87\xe7\xad\xbe 50: 93,829 (0.0248%)\n\xe6\xa0\x87\xe7\xad\xbe 150: 8,701 (0.0023%)\n\xe6\xa0\x87\xe7\xad\xbe 200: 895,451 (0.2364%)\nBoundary\xe6\xa3\x80\xe6\x9f\xa5\xe9\x80\x9a\xe8\xbf\x87\n\n========== 4. \xe5\xbd\x92\xe4\xb8\x80\xe5\x8c\x96\xe5\x8f\x82\xe6\x95\xb0\xe6\xa3\x80\xe6\x9f\xa5 ==========\nMean: [0.3627201  0.39025107 0.37110543]\nStd:  [0.10047031 0.0910495  0.08639941]\n\n========== 5. DataLoader\xe6\xa3\x80\xe6\x9f\xa5 ==========\n\xe6\x95\xb0\xe6\x8d\xae\xe9\x9b\x86\xe6\x95\xb0\xe9\x87\x8f: 1400\n\xe8\xae\xad\xe7\xbb\x83Batch: 350\nBatch Size: 4\nBoundary\xe8\xb7\xaf\xe5\xbe\x84\xe5\x85\xa8\xe9\x83\xa8\xe6\x8c\x87\xe5\x90\x91\xe6\x96\xb0\xe5\xae\x9e\xe9\xaa\x8c\xe7\x9b\xae\xe5\xbd\x95\n\n\xe9\xa6\x96\xe4\xb8\xaaBatch:\nImage: shape=(4, 3, 352, 352), range=[-4.2952, 7.2789]\nMask: shape=(4, 1, 352, 352), range=[0.0000, 1.0000]\nGT: shape=(4, 1, 352, 352), range=[0.0000, 1.0000]\nBoundary: shape=(4, 1, 352, 352), range=[0.0000, 200.0000]\nGray: shape=(4, 1, 352, 352), range=[0.0012, 1.0000]\n\n\xe5\xae\x9e\xe9\x99\x85\xe9\x81\x8d\xe5\x8e\x86Batch: 350\n\xe9\x9b\xb6\xe7\x9b\x91\xe7\x9d\xa3\xe5\x9b\xbe\xe7\x89\x87: 2\n\xe9\x9b\xb6\xe7\x9b\x91\xe7\x9d\xa3Batch: []\n\xe6\x9c\x80\xe5\xb0\x8fBatch\xe6\x9c\x89\xe6\x95\x88\xe5\x83\x8f\xe7\xb4\xa0\xe6\x95\xb0: 4244.0\n\xe5\xae\x8c\xe6\x95\xb4DataLoader\xe6\xa3\x80\xe6\x9f\xa5\xe9\x80\x9a\xe8\xbf\x87\n\n==========================================\nALL TESTS PASSED\nS-EOR FULL PREPARATION ACCEPTED\nCAM: 1400 / 1400\nBoundary: 1400 / 1400\nDataLoader: 350 / 350\n==========================================\n'
TEXT_SUFFIXES = {".py", ".sh", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".md", ".txt", ".log", ".csv", ".patch"}
DATA_ROOTS = {"datasets", "results", "outputs", "test_results", "checkpoints", ".git", ".venv", "envs"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def git(repo, *args, env=None, data=None, check=True):
    call_env = dict(os.environ if env is None else env)
    call_env["GIT_OPTIONAL_LOCKS"] = "0"
    proc = subprocess.run(["git", "-C", str(repo), *args], input=data, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, env=call_env)
    if check and proc.returncode:
        # Do not echo arbitrary captured content or credential-bearing URLs.
        raise RuntimeError("Git 操作失败: " + args[0] + "; 请在原终端检查认证或 Git 配置。")
    return proc


def output(repo, *args, **kwargs):
    return git(repo, *args, **kwargs).stdout.decode("utf-8", "surrogateescape").strip()


def safe_bytes(repo, rel):
    p = repo / rel
    if p.is_symlink():
        return os.fsencode(os.readlink(p)), "120000"
    if os.path.commonpath([str(p.resolve()), str(repo)]) == str(repo) and p.is_file():
        return p.read_bytes(), "100755" if p.stat().st_mode & stat.S_IXUSR else "100644"
    if not p.exists():
        return None, None
    raise RuntimeError("不支持的归档路径: " + rel)


def exclusion(rel, tracked=False):
    p = PurePosixPath(rel)
    if any(x in DATA_ROOTS or x == "__pycache__" for x in p.parts) or p.suffix in {".pyc", ".pyo", ".pth", ".pt", ".npy", ".npz"}:
        return "数据、权重、预测或缓存；保留原文件"
    if any(re.search(r"(?:backup|\.bak|\.before|\.pre_fix|before_A)", x, re.I) for x in p.parts):
        return "历史备份；保留原文件"
    if not tracked and p.name not in {".gitignore", ".gitattributes", "LICENSE", "LICENSE.md", "Makefile"} and p.suffix.lower() not in TEXT_SUFFIXES:
        return "非本次源码/文本记录；保留原文件"
    if p.name.startswith("-remote") or p.name.startswith("experiments logs") or p.name.startswith("form ==="):
        return "误生成的终端帮助文件；保留原文件"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="/home/data2/XintongHu/SBA-Net")
    parser.add_argument("--branch", default=BRANCH)
    parser.add_argument("--push", action="store_true", help="创建本地分支后推送到 personal 并核验 SHA")
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    if Path(output(repo, "rev-parse", "--show-toplevel")).resolve() != repo:
        raise RuntimeError("--repo 必须是仓库根目录")
    head = output(repo, "rev-parse", "HEAD")
    branch = args.branch
    git(repo, "check-ref-format", "--branch", branch)
    if git(repo, "show-ref", "--verify", "--quiet", "refs/heads/" + branch, check=False).returncode == 0:
        branch += "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    # Check author identity before saving anything; do not invent an author.
    if git(repo, "var", "GIT_AUTHOR_IDENT", check=False).returncode:
        raise RuntimeError("尚未配置提交署名。请先设置 git config user.name 和 git config user.email，再重跑。")
    if args.push:
        urls = output(repo, "remote", "get-url", "--push", "--all", "personal").splitlines()
        target = re.compile(r"(?:git@(?:github-sbanet|github\.com):|https://github\.com/)sanwiches/SBA-Net(?:\.git)?")
        if len(urls) != 1 or not target.fullmatch(urls[0]):
            raise RuntimeError("personal 的推送地址不是预期的 sanwiches/SBA-Net；未修改远程配置。")
    status_before = git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all").stdout
    index_path = Path(output(repo, "rev-parse", "--git-path", "index"))
    if not index_path.is_absolute():
        index_path = repo / index_path
    index_before = index_path.read_bytes() if index_path.exists() else b""
    stages = git(repo, "ls-files", "--stage", "-z").stdout.split(b"\0")
    tracked = set()
    for entry in filter(None, stages):
        info, name = entry.split(b"\t", 1)
        if info.split()[2] != b"0":
            raise RuntimeError("存在未解决冲突，未创建归档分支。")
        if info.split()[0] == b"160000":
            raise RuntimeError("检测到子模块，需要先记录其独立工作树。")
        tracked.add(os.fsdecode(name))
    base_entries = git(repo, "ls-tree", "-r", "--name-only", "-z", head).stdout
    tracked.update(os.fsdecode(p) for p in base_entries.split(b"\0") if p)
    new = git(repo, "ls-files", "--others", "--exclude-standard", "-z").stdout
    paths = tracked | {os.fsdecode(p) for p in new.split(b"\0") if p}
    # Include ignored source/config scripts too, while respecting explicit data roots.
    for root_name in ("core", "model", "config", "tools"):
        for root, dirs, files in os.walk(repo / root_name, followlinks=False):
            dirs[:] = [d for d in dirs if d not in DATA_ROOTS and d != "__pycache__"]
            for name in files:
                rel = (Path(root) / name).relative_to(repo).as_posix()
                if exclusion(rel) is None:
                    paths.add(rel)
    content, excluded = {}, []
    for rel in sorted(paths):
        reason = exclusion(rel, rel in tracked)
        if reason:
            excluded.append({"path": rel, "reason": reason})
            continue
        data, mode = safe_bytes(repo, rel)
        if data is None:
            continue
        if len(data) > 8 * 1024 * 1024:
            if rel in tracked or PurePosixPath(rel).suffix in {".py", ".sh", ".json", ".yaml", ".yml"}:
                raise RuntimeError("源码或已跟踪文件过大，未静默省略: " + rel)
            excluded.append({"path": rel, "reason": "超过 8 MiB 的文本日志；原件保留"})
            continue
        if SECRET.search(data):
            raise RuntimeError("候选文件含访问凭据，停止上传；请处理文件: " + rel)
        content[rel] = (data, mode)
    spatial = "model/backbone/SpatialPath.py"
    references = [p for p, (data, _) in content.items() if p != spatial and PurePosixPath(p).suffix in {".py", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".sh"}
                  and b"spatialpath" in data.lower() and not p.startswith("experiments/")]
    spatial_bytes = content.get(spatial)
    if spatial_bytes and not references:
        del content[spatial]
        excluded.append({"path": spatial, "reason": "其他现存源码/配置未引用，单独保存的骨干实验文件"})
    generated = {
        DOC + "/README.md": GUIDE.encode(), DOC + "/modifications.md": MODIFICATIONS.encode(),
        DOC + "/results.md": RESULTS.encode(),
        DOC + "/metrics_reported.json": (json.dumps(METRICS, ensure_ascii=False, indent=2) + "\n").encode(),
    }
    run = repo / "results" / RUN
    artifacts = {"reported_run": RUN, "files": {}, "metrics_match_reported": None}
    for label, p in {"metrics": run / "evaluation_test600_20261203/metrics/metrics.json",
                     "checkpoint": run / "checkpoints/80-ckpt.pth", "train_log": run / "train.log"}.items():
        info = {"path": p.relative_to(repo).as_posix(), "exists": p.is_file()}
        if p.is_file():
            before = p.stat()
            h = hashlib.sha256()
            with p.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(chunk)
            after = p.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError("实验文件仍在变化，请待写入结束后归档: " + info["path"])
            info.update(size=after.st_size, sha256=h.hexdigest())
            if label == "metrics":
                data = p.read_bytes()
                actual = json.loads(data)
                artifacts["metrics_match_reported"] = actual == METRICS
                generated[DOC + "/metrics_server.json"] = data
            if label == "train_log":
                with p.open("rb") as stream:
                    stream.seek(max(0, after.st_size - 65536))
                    data = b"\n".join(stream.read().splitlines()[-80:]) + b"\n"
                generated[DOC + "/evidence/train_tail.log"] = data
        artifacts["files"][label] = info
    validations = [repo / "final_validation_20261203.txt", run.parent / "final_validation_20261203.txt"]
    validation = next((p for p in validations if p.is_file()), None)
    generated[DOC + "/evidence/final_validation_20261203.txt"] = VALIDATION_RECORD
    artifacts["validation_provenance"] = "用户提供的本地验证记录，随归档工具携带"
    if validation:
        generated[DOC + "/evidence/final_validation_server.txt"] = validation.read_bytes()
        artifacts["server_validation_path"] = validation.relative_to(repo).as_posix()
    for config in (run / "config.json", run / "config.py", run / "config.yaml"):
        if config.is_file():
            generated[DOC + "/evidence/" + config.name] = config.read_bytes()
    generated[DOC + "/run_artifacts.json"] = (json.dumps(artifacts, ensure_ascii=False, indent=2) + "\n").encode()
    generated["tools/archive_sbanet_reproduction.py"] = Path(__file__).read_bytes()
    # Byte hashes refer to the captured working files, before adding documentation.
    manifest = {"archive_time_utc": datetime.now(timezone.utc).isoformat(), "experiment_date": "2026-12-03",
                "base_commit": head, "branch": branch, "archive_python": sys.version,
                "source_association": "用户确认当前代码曾成功运行；本次未重训、未重算指标",
                "spatialpath_references": references, "spatialpath_included": spatial in content,
                "source_files": {p: {"sha256": digest(data), "mode": mode} for p, (data, mode) in content.items()},
                "excluded": excluded,
                "model_return_statements": [line.strip() for line in content.get("model/networks/SSBANet.py", (b"", ""))[0].decode("utf-8", "replace").splitlines() if line.lstrip().startswith("return ")]}
    generated[DOC + "/archive_manifest.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
    for p, data in generated.items():
        if p in content:
            raise RuntimeError("归档文档路径已存在，避免覆盖: " + p)
        if SECRET.search(data):
            raise RuntimeError("实验记录含访问凭据，未上传: " + p)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    record = Path(tempfile.mkdtemp(prefix="SBA-Net_archive_" + stamp + "_", dir=str(repo.parent)))
    (record / "status_before.bin").write_bytes(status_before)
    (record / "worktree_before.patch").write_bytes(git(repo, "diff", "--binary", "HEAD").stdout)
    (record / "staged_before.patch").write_bytes(git(repo, "diff", "--binary", "--cached").stdout)
    if spatial_bytes and not references:
        (record / "SpatialPath.py").write_bytes(spatial_bytes[0])
    (record / "archive_manifest.json").write_bytes(generated[DOC + "/archive_manifest.json"])
    # Write directly to a disposable index. The user's active index is never used.
    env = os.environ.copy()
    env["GIT_INDEX_FILE"] = str(record / "archive.index")
    git(repo, "read-tree", head, env=env)
    index_entries = []
    for rel in sorted(paths):
        if rel in content:
            data, mode = content[rel]
            sha = output(repo, "hash-object", "-w", "--stdin", "--no-filters", data=data)
            index_entries.append((mode + " " + sha + "\t").encode() + os.fsencode(rel) + b"\0")
        elif rel in tracked:
            index_entries.append(b"0 " + b"0" * 40 + b"\t" + os.fsencode(rel) + b"\0")
    for rel, data in generated.items():
        sha = output(repo, "hash-object", "-w", "--stdin", "--no-filters", data=data)
        index_entries.append(("100644 " + sha + "\t" + rel).encode() + b"\0")
    git(repo, "update-index", "-z", "--index-info", env=env, data=b"".join(index_entries))
    # Add a discoverable link without rewriting the working copy of the author README.
    readme = "README.md"
    old_readme = content.get(readme, (b"", "100644"))[0]
    note = ("## S-EOR 复现归档（2026-12-03）\n\n当前分支保存用户已运行成功的代码。"
            "修改原因、运行证据、精确指标及限制见 [复现说明](" + DOC + "/README.md)。\n\n").encode()
    sha = output(repo, "hash-object", "-w", "--stdin", "--no-filters", data=note + old_readme)
    git(repo, "update-index", "--add", "--cacheinfo", "100644," + sha + "," + readme, env=env)
    # The archive tool is self-contained and need not duplicate itself in the patch.
    patch = git(repo, "diff", "--cached", "--binary", head, "--", "core", "model", "config", "tools", "run_sample.py", "main.py", ":(exclude)tools/archive_sbanet_reproduction.py", env=env).stdout
    patch_sha = output(repo, "hash-object", "-w", "--stdin", "--no-filters", data=patch)
    git(repo, "update-index", "--add", "--cacheinfo", "100644," + patch_sha + "," + DOC + "/source_changes.patch", env=env)
    # Detect simultaneous edits before creating a visible branch or pushing.
    for rel, (data, mode) in content.items():
        if safe_bytes(repo, rel) != (data, mode):
            raise RuntimeError("归档时文件发生变化，未创建分支: " + rel)
    if output(repo, "rev-parse", "HEAD") != head or index_path.read_bytes() != index_before:
        raise RuntimeError("原分支或暂存区在归档期间发生变化，未推送。")
    if git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all").stdout != status_before:
        raise RuntimeError("归档时工作区文件清单发生变化，未推送。")
    tree = output(repo, "write-tree", env=env)
    message = ("Archive successful S-EOR SBA-Net reproduction (2026-12-03)\n\n"
               "Preserve the live working-tree source, document adaptations and reported\n"
               "600-image metrics, and record artifacts without changing active files.\n")
    commit = output(repo, "commit-tree", tree, "-p", head, data=message.encode())
    git(repo, "update-ref", "refs/heads/" + branch, commit, "0" * 40)
    result = {"branch": branch, "commit": commit, "base": head, "record_dir": str(record),
              "working_tree_preserved": True, "push_verified": False}
    result_file = record / "archive_result.json"
    result_file.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("已创建归档分支:", branch)
    print("提交:", commit)
    print("原分支、工作文件、暂存区保持原样。记录目录:", record)
    if args.push:
        push = git(repo, "push", "personal", "refs/heads/" + branch + ":refs/heads/" + branch, check=False)
        remote = git(repo, "ls-remote", "--exit-code", "personal", "refs/heads/" + branch, check=False)
        lines = remote.stdout.decode().splitlines()
        if remote.returncode != 0 or len(lines) != 1 or lines[0].split()[0] != commit:
            print("远端尚未核验成功；本地提交已保留。可重试以下命令:")
            print("git -C", shlex.quote(str(repo)), "push personal", shlex.quote("refs/heads/" + branch + ":refs/heads/" + branch))
            print("git -C", shlex.quote(str(repo)), "ls-remote personal", shlex.quote("refs/heads/" + branch))
            raise RuntimeError("未确认远端分支指向上述提交，不能报告推送成功。")
        result["push_verified"] = True
        result["url"] = "https://github.com/sanwiches/SBA-Net/tree/" + branch
        result_file.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("PUSH VERIFIED:", commit)
        print(result["url"])
    else:
        print("尚未推送；加 --push 可完成服务器上传及远端核验。")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError) as exc:
        print("归档未完成:", exc, file=sys.stderr)
        sys.exit(1)
