# 更换骨干为 Swin 线

[返回七条实验线总览](README.md)

统一标识：`backbone-swin`。核对日期：2026-12-10（北京时间）。

## 实际改动

采用 Swin-Tiny、VGG 浅层 stem 与五级特征适配，保留 SBA-Net 的解码器及原损失。VGG浅层stem不等于仍使用完整VGG骨干。

## 已完成结果

S1 的历史训练 run 为 `swin_s1_20261204_201640_ded782cf`，固定第80轮并完成600图评价。

| 指标 | VGG历史基线 | Swin-S1 | 后者−前者 |
| --- | ---: | ---: | ---: |
| S-measure ↑ | 0.86393 | 0.75907 | -0.10485 |
| Weighted-F ↑ | 0.75205 | 0.46809 | -0.28396 |
| Fmax ↑ | 0.81990 | 0.70779 | -0.11212 |
| Emax ↑ | 0.93852 | 0.86620 | -0.07232 |
| MAE ↓ | 0.01514 | 0.03373 | +0.01859 |

九项正式指标均退化。已观察到主体低响应、细长目标遗漏及部分宽大中央误响应；这些形态尚不能单独定位到布局、位置编码或某一个模块。

## 与联合线的关系

`src/sbanet_swin` 的冻结源码可用于核对骨干接口。加入NAMLab区域损失的训练与评价见 [Swin＋NAMLab区域损失线](swin-namlab-region-loss.md)。骨干线S1与联合线S2需分别记录，不通过历史D2编号推断模型。

## 代码与证据

- [Swin-S1：正式指标与同图复核](https://github.com/sanwiches/SBA-Net/tree/9ef722855df0535b0b560435ea451cda4c38f7c2/docs/visualization/swintiny_s1_20261205)
- [Swin骨干与适配器源码快照](https://github.com/sanwiches/SBA-Net/tree/22b97446c7592069e0f0350ab28c3adf36c2b512/src/sbanet_swin)
