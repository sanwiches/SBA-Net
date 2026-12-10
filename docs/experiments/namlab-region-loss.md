# 损失函数引入 NAMLab 区域监督线

[返回七条实验线总览](README.md)

统一标识：`namlab-region-loss`。核对日期：2026-12-10（北京时间）。

## 实际改动

本线的已完成实验是 **VGG16＋NAMLab区域辅助损失**。区域依据纯FG／纯BG涂鸦种子传播标签；冲突、无种子区域忽略；新增mask排除原始涂鸦像素。

`L = L_SBA + 0.10 L_coarse + 0.15 L_middle + 0.25 L_fine`。

三层masked BCE作用于同一份显著性logits，分别按有效像素归一化；空项为零，不重新分配权重。它们不是三个新增预测分支。本线不修改CAM生成路径。

## 配对与结果

训练 run：`SBA-Net-NAMLab/runs/train_pair_20261205T035828Z_8b758a0c`。B1关闭区域项，R1启用三层区域项；均完成80轮、28,000次更新，初值及80轮数据流一致。训练分支中`evaluation_performed=false`仅表示当时尚未评价，后续正式评价已归档。

| 指标 | VGG配对B1 | VGG区域R1 | 后者−前者 |
| --- | ---: | ---: | ---: |
| S-measure ↑ | 0.86505 | 0.86259 | -0.00245 |
| Weighted-F ↑ | 0.77606 | 0.73444 | -0.04162 |
| Fmax ↑ | 0.81968 | 0.81057 | -0.00911 |
| Emax ↑ | 0.93777 | 0.93310 | -0.00467 |
| MAE ↓ | 0.01405 | 0.01553 | +0.00148 |

九项正式指标均退化。监督全量可视化共1400张，覆盖率、FG/BG构成、重复监督与候选层关系已分析；它们不等于伪标签dense GT准确率。

## 身份更正与复用

旧`prior_test600/ANALYSIS.md`曾把这一批VGG结果写成MiT；后续人工审阅已按实际`SSBANet_Vgg16()`和strict权重加载更正。B1只是组别名，不能据此认定MiT-B1。

与新骨干组合的结果分别见 [MiT联合线](mitb1-namlab-region-loss.md) 与 [Swin联合线](swin-namlab-region-loss.md)。

## 代码与证据

- [NAMLab区域数据、损失与训练实现](https://github.com/sanwiches/SBA-Net/tree/a6f2a0d1c861fb4c4576be534f42473f1f4d8942/namlab)
- [VGG配对80轮训练完成记录](https://github.com/sanwiches/SBA-Net/tree/d02acd671c70eb41be44fa4683e44ac3a42c452f/records/namlab/train_pair_20261205T035828Z_8b758a0c)
- [VGG配对600图正式评价](https://github.com/sanwiches/SBA-Net/tree/a0de0ddc63354aee8c23e5e863df4f9a9a4003cd/records/namlab/training_visualization_analysis_20261209T120530Z_9da04925/prior_evaluation600)
- [VGG身份更正与人工复核](https://github.com/sanwiches/SBA-Net/tree/a0de0ddc63354aee8c23e5e863df4f9a9a4003cd/records/namlab/training_visualization_review_20261209T130000Z_3960cc9)
- [1400图训练监督与统计](https://github.com/sanwiches/SBA-Net/tree/a0de0ddc63354aee8c23e5e863df4f9a9a4003cd/records/namlab/training_visualization_analysis_20261209T120530Z_9da04925)
