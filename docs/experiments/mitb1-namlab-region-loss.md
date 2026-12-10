# MiT-B1 线加入 NAMLab 区域损失线

[返回七条实验线总览](README.md)

统一标识：`mitb1-namlab-region-loss`。核对日期：2026-12-10（北京时间）。

## 实际模型与改动

MiT-B1＋SpatialPath＋五级特征适配，保留原SBA解码器与边界分支；新增NAMLab区域辅助损失。训练源码直接实例化`MiT_B1`，模型源文件及锁定清单指纹与训练记录一致。

旧归档名为D1；其内部B1是无区域损失对照，R1启用`[0.10,0.15,0.25]`。B1不等于“骨干名MiT-B1”的缩写。

## 已完成训练与配对

服务器项目：`SBA-Net-MiTB1-NAMLab-D1`。

| 组 | 训练run | epoch80 checkpoint SHA256 |
| --- | --- | --- |
| B1 | `train_B1_20261205T112951Z_3376c1c5` | `d1501cb6c3dbe898db645ba439a572cbf1db0722cb37c9b0e534967737384ef2` |
| R1 | `train_R1_20261205T174213Z_d33c3689` | `7860aa13dcd611de1d8f7cfc45dd8b25efd17a1b2743a879654d9f94b0ee2142` |

均完成80轮、28,000次更新；初始全模型、源文件、输入和环境指纹一致，80轮数据流一致；固定第80轮在同一600图测试集评价。

| 指标 | MiT配对B1 | MiT区域R1 | 后者−前者 |
| --- | ---: | ---: | ---: |
| S-measure ↑ | 0.86852 | 0.85213 | -0.01639 |
| Weighted-F ↑ | 0.77715 | 0.68906 | -0.08809 |
| Fmax ↑ | 0.81824 | 0.80839 | -0.00985 |
| Emax ↑ | 0.93885 | 0.93562 | -0.00323 |
| MAE ↓ | 0.01135 | 0.01563 | +0.00429 |

九项指标全部退化；已归档58个测试案例、6个训练监督样本。该配对结果支持诊断当前监督配置，不能扩展为所有NAMLab方案无效。

## 后续子实验

在MiT上去粗层`[0,0.15,0.25]`、将粗层权重转到细层`[0,0.15,0.35]`，以及借鉴NESS边界监督均为待实施／验证方案。当前Swin NoCoarse的进度不能归入MiT。早期纯骨干run与本线配对B1分别保留。

## 代码与证据

- [MiT联合实验训练与评价源码](https://github.com/sanwiches/SBA-Net/tree/8afec8f640f2c258b2f074d34bae4107b5deeb2b/d1)
- [MiT配对训练、指标与checkpoint来源](https://github.com/sanwiches/SBA-Net/tree/d35a53bc91e5111f4bb834b1e01c09a1feee74d9/docs/d1/results_20261209)
- [MiT预测对照图和训练监督示例](https://github.com/sanwiches/SBA-Net/tree/d35a53bc91e5111f4bb834b1e01c09a1feee74d9/artifacts/d1/visualization_20261209T111428Z_3381941)
