# NAMLab 训练可视化归档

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
cd records/namlab/training_visualization_analysis_20261209T120530Z_9da04925
sha256sum -c manifest.sha256
```

提交通过临时 Git 索引创建，父提交为源 HEAD；只新增本目录，原工作区分支和暂存区均保留。使用 --push 时推送至单独的 results/ 分支，不强推现有分支。提交哈希及远程核验回执保存在 runs/ 下另一个新文件，并显示在终端；该回执不自称已经包含在它所描述的提交中。
