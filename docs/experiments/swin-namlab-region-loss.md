# Swin 线加入 NAMLab 区域损失线

[返回七条实验线总览](README.md)

统一标识：`swin-namlab-region-loss`。核对日期：2026-12-10（北京时间）。

## 实际模型与改动

Swin-Tiny＋VGG浅层stem＋特征适配，叠加NAMLab区域辅助损失`[0.10,0.15,0.25]`，原损失系数1。旧称S2；部分工具、结果分支名写作D2，实际模型以源码和指纹为准。

## 已完成训练与评价

训练run：`train_20261209T125540Z_f1eb783a`；训练源码`22b97446c7592069e0f0350ab28c3adf36c2b512`。80轮、28,000次更新，固定epoch80 checkpoint SHA256：`6a1a77a6d1a01928e7e8343ab3d3e003e08bbe4163065ee819d9c97256979666`。

600图评价run：`test600_20261210T035825Z_ffad8620`，结果提交`ad5c1e628202b2e117152d06f110cfd621f6a2f3`，包含VGG／S1／S2重新评分、逐图CSV及可视化。

| 指标 | Swin-S1 | Swin＋NAMLab | 后者−前者 |
| --- | ---: | ---: | ---: |
| S-measure ↑ | 0.75907 | 0.80555 | +0.04648 |
| Weighted-F ↑ | 0.46809 | 0.57530 | +0.10721 |
| Fmax ↑ | 0.70779 | 0.78534 | +0.07755 |
| Emax ↑ | 0.86620 | 0.91735 | +0.05115 |
| MAE ↓ | 0.03373 | 0.03455 | +0.00081 |

相对S1八项正式指标改善，MAE略差，整体仍低于历史VGG基线。S2从ImageNet初始化重新训练，没有从S1末轮续训；历史初值及数据轨迹未逐字节配对，不宣称严格同轨迹消融。

## NoCoarse子实验：训练快照，不是正式结果

源码：`exp/swin-s2-nocoarse-20261209`，将区域系数从`[0.10,0.15,0.25]`变为`[0,0.15,0.35]`。

已找到结果分支`results/swin-s2-nocoarse-train_20261210T030131Z_a18afbf9`。固定快照`687adf06d2dec228683617d484dbb2a42e069a1a`中的状态更新时间为 **2026-12-10 12:29:58（北京时间）**：完成20/80轮、7,000次更新，`state=training`、`evaluation_run=false`。这是快照时的状态，不是对当前服务器进度的实时断言。

本消融属于Swin联合线，不归为MiT实验。训练损失不替代正式测试指标。

## 代码与证据

- [Swin联合实验80轮训练快照](https://github.com/sanwiches/SBA-Net/tree/6d79d1711ffc72d3e62c52299d7459c67a47579b)
- [Swin联合实验600图正式评价与可视化](https://github.com/sanwiches/SBA-Net/tree/ad5c1e628202b2e117152d06f110cfd621f6a2f3/docs/evaluation/d2/test600_20261210T035825Z_ffad8620)
- [Swin去粗层权重消融的配置来源](https://github.com/sanwiches/SBA-Net/blob/46a7a4477e303e1f461a987c7faed5cd34d4b9f9/provenance/nocoarse_parent.json)
- [Swin去粗层训练状态快照](https://github.com/sanwiches/SBA-Net/blob/687adf06d2dec228683617d484dbb2a42e069a1a/summary.json)
