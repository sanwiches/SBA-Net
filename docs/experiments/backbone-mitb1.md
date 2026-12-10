# 更换骨干为 MiT-B1 线

[返回七条实验线总览](README.md)

统一标识：`backbone-mitb1`。核对日期：2026-12-10（北京时间）。

## 实际改动

采用 MiT-B1、SpatialPath 与五级特征适配，替代原 VGG 特征提取接口；保留 SBA-Net 解码器、边界分支及原损失。它不是完整 SegFormer，也不能将组合收益单独归因于 MiT 编码器。

## 已完成结果

早期骨干 run 为 `train_isolated_20261204_140430_7eaa61a6`，固定第80轮，600图评价；checkpoint SHA256 为 `fb4d0440a478efb8613c68d7a914c2cbfd693904bc7da4c5f0f2521da81d768e`。

| 指标 | VGG历史基线 | MiT早期骨干组合 | 后者−前者 |
| --- | ---: | ---: | ---: |
| S-measure ↑ | 0.86393 | 0.86973 | +0.00580 |
| Weighted-F ↑ | 0.75205 | 0.77567 | +0.02362 |
| Fmax ↑ | 0.81990 | 0.82033 | +0.00042 |
| Emax ↑ | 0.93852 | 0.94131 | +0.00278 |
| MAE ↓ | 0.01514 | 0.01266 | -0.00248 |

九项指标中七项改善；F-adaptive 与 E-adaptive 下降。部分主体漏检恢复，但飞机细部、河段连续性及新增背景扩张仍需分析。

## 与联合线的关系

MiT 原始实现的已归档源码快照保存在联合分支的 `vendor/mit_source`；该快照作为模型身份依据。早期骨干 checkpoint 与后来联合实验的 B1 是不同运行。联合线的新配对 B1 的 S-measure 为0.86852，不能拿早期0.86973替换它计算区域损失增量。

加入区域辅助损失的结果见 [MiT-B1＋NAMLab区域损失线](mitb1-namlab-region-loss.md)。

## 代码与证据

- [早期MiT骨干：正式指标与同图复核](https://github.com/sanwiches/SBA-Net/tree/fe7a3439071aae448da7068e895d2d6b32686c9d/docs/visualization/mitb1_20261205)
- [MiT-B1与SpatialPath的实际适配器源码](https://github.com/sanwiches/SBA-Net/blob/8afec8f640f2c258b2f074d34bae4107b5deeb2b/vendor/mit_source/model/backbone/SBAFeatureAdapter.py)
