# S-EOR 基线可视化与案例分析

已完成23张原始文件复核，69个输入哈希及诊断值全部与上一轮记录一致。[更新分析报告](analysis_detail.md)、[20个精选案例](representative_samples.csv)、[原始输入生成的精选总览](figures/selected20_detail_overview.jpg)、[局部与文件校验记录](detail_review_manifest.json)。首轮总览级报告与18张裁剪总览作为阶段记录保留。

固定基线为 [`ef0a107`](https://github.com/sanwiches/SBA-Net/commit/ef0a10717683a2781c04c575b3ef1fd894b10829)，训练 run 为 `sbanet_s_eor_normfix_tf030_20261203_061450/train_20261203_065536_retry`。本分支用于追加诊断工具及后续案例分析，已运行的源码保持基线内容。

## 先生成可视化

在 Linux 服务器执行以下命令即可取得工具；不用切换当前分支或处理现有未提交代码：

```bash
cd /home/data2/XintongHu/SBA-Net
git fetch personal analysis/s-eor-baseline-visualization-20261204
git show FETCH_HEAD:tools/diagnostics/visualize_baseline.py > /tmp/visualize_sbanet_baseline.py
PY=/home/data2/XintongHu/GeleNet/envs/sbanet_repro/bin/python
"$PY" /tmp/visualize_sbanet_baseline.py --repo /home/data2/XintongHu/SBA-Net \
  --out /home/data2/XintongHu/SBA-Net/results/baseline_visualization_20261204_gtfix
```

使用已有训练环境中的 Python，仅需 NumPy 和 Pillow，不需要 GPU。如果这个解释器路径已迁移，换成当前 `sbanet_repro` 环境的 Python。脚本会即时显示四个阶段及每 50 张的进度。

默认读取：

```text
datasets/SBA-Net_S-EOR/inspection_extracted_v1/S-EOR/test/image/
datasets/SBA-Net_S-EOR/inspection_extracted_v1/S-EOR/test/gt/
results/sbanet_s_eor_normfix_tf030_20261203_061450/train_20261203_065536_retry/evaluation_test600_20261203/predictions/
```

若默认数据目录不存在，会检查项目 `datasets/` 下几种常见迁移位置；只有唯一匹配时才使用并打印实际路径，多份匹配会停止。支持 `--images`、`--gt`、`--preds` 显式指定目录。要求三者 ID 集合相同且均为 600 张；重复 ID、尺寸不符或非灰度预测会报错。不会自动缩放掩盖对齐问题。

输出到 `results/baseline_visualization_20261204/`，已存在时拒绝覆盖；可用 `--out` 指定新目录。生成：

- `overview_random12.jpg`：固定随机种子选取 12 张，先观察整体表现。
- `overview_candidates.jpg` 和 `candidate_panels/`：自动候选及其六联图。
- `per_image_diagnostics.csv`：全部 600 张的诊断统计和输入文件 SHA256。
- `candidate_samples.csv`：候选 ID、筛选理由和待填写的人工分析字段。
- `manifest.json`：基线提交、运行目录、路径、阈值、随机种子及分析范围。
- `review_packet.zip`：两张总览、两个 CSV、manifest 和阅读说明，适合先传回对话讨论。

六联图依次为原图、GT、保存的预测灰度图、0.5 阈值二值预测、错误图、原图上的错误叠加。错误图绿色为 TP，红色为 FP，蓝色为 FN，黑色为 TN。

## 保持显示与评价口径清楚

GT 读取严格沿用用户在 2026-12-03 实际执行的正式评价代码：`np.asarray(im.convert("L"))`，随后 `g > 127` 二值化。RGB 通道不要求相同，调色板、灰度和 1-bit 文件也经同一转换；不使用任一通道非零、RGB 最大值或调色板索引判断前景。原 GT 文件不作修改。CSV 记录 GT 原始模式、转换后最小/最大值和中间灰度像素数，manifest 记录转换规则与模式计数。

先前版本要求 GT 已是二值灰度，导致真实 `0006` RGB GT 被拒绝。此为可视化工具兼容修复，不改变原正式评价或训练结果。上面的重跑命令显式使用 `_gtfix` 输出目录，保留此前未完成目录。

灰度预测用保存值除以 255，不做逐图 min-max 拉伸。预测显示范围统一为 0–255；不依据每张图的最佳阈值展示二值结果。此处 MAE、IoU、precision、recall 只作为诊断和筛选依据，不能替代原先已经归档的正式 S/F/E/Weighted-F 指标。

不直接用 GT 为空的样本充当高 IoU 成功案例。两者均为空时 IoU 留空；GT 为空时 recall 留空。小目标候选定义为 GT 前景占比不超过 1%；这一阈值是预先选定的筛选规则，不是类别标签。

## 人工选择约 12–20 个代表案例

先看固定随机样本，再看高 IoU、中间 IoU、漏检、误报、小目标和空 GT 候选。保留有代表性的成功、一般和失败案例；细长目标断裂、边界偏移、相邻目标粘连及背景干扰需要人工看图确认，自动排序不能给出这些结论。

逐例记录：样本 ID、自动筛选原因、人工场景类别、可直接观察的现象、对应诊断统计，以及需要进一步验证的解释。将“画面中观察到什么”与“可能为什么”分开。单个案例不证明全测试集存在同样问题，也不证明 NAMLab 一定能改善结果。

旧目录 `train_20261203_065038/visualization/` 中的 CAM/伪边界拼图属于训练预处理材料，不作为完成 80 轮后的测试显著性预测。

## 后续同步至 GitHub 的内容

在本目录追加 `representative_samples.csv`、`analysis.md` 和少量 `figures/`，并保存诊断脚本与 manifest。每张图对应明确 ID、固定基线、保存预测来源及筛选理由。可将固定随机总览一并保留以展示选图背景；完整 600 张预测和大权重留在服务器。

真实诊断数据及总览级分析现已归档。继续补充详细材料时，可执行：

```bash
cd /home/data2/XintongHu/SBA-Net &&
git fetch personal analysis/s-eor-baseline-visualization-20261204 &&
git show FETCH_HEAD:tools/diagnostics/visualize_baseline.py > /tmp/visualize_sbanet_baseline.py &&
git show FETCH_HEAD:tools/diagnostics/export_baseline_review_details.py > /tmp/export_baseline_review_details.py &&
/home/data2/XintongHu/GeleNet/envs/sbanet_repro/bin/python /tmp/export_baseline_review_details.py
```

导出 `results/baseline_visualization_20261204_gtfix/detail_review_packet.zip`。它包含 18 个初选案例及另外五张高 MAE 样本的原图、原 GT、原预测和六联图；每个原始文件先与旧 CSV 的 SHA256 核对，输入变化会停止。完成后上传该 ZIP，可继续原分辨率复核。

上述详细包现已收到并审阅，当前无须重复导出。若需重建本轮核验及图稿，可在拥有输入包和依赖的工作目录执行：

```bash
python tools/diagnostics/review_baseline_details.py /path/to/detail_review_packet.zip --out /path/to/detail_extracted
python tools/diagnostics/build_detailed_review_figures.py --source /path/to/detail_extracted
```

核验工具会与仓库原600张CSV比对，重算23张数据；图稿工具保存固定20张的人工审阅说明、原像素局部位置、8邻域结构统计和图稿哈希。原始输入包继续由用户保存，仓库仅同步代表图和必要复核数据。
