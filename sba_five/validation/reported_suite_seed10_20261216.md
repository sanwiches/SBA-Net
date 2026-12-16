# SBA-Net 四骨干实验记录

记录日期：2026-12-16。证据来自用户粘贴的 metrics.json 与队列日志；队列以 Requested experiment queue completed 结束。尚未直接取得服务器权重、掩膜与逐图 CSV。SMT 的完整指标来自 2026-12-14 回执，其他三组来自 2026-12-16 回执。

本次队列的四组均已报告完成。TransNeXt-Micro（transnext_micro）是优先继续验证的候选，在本轮四组中七项指标最佳；P2T-B 的 F-adaptive、E-adaptive 最佳，但 S、wF、MAE 最差。不能仅凭自适应阈值指标选择 P2T。

| 模型 | S ↑ | wF ↑ | Fmax ↑ | MAE ↓ |
|---|---:|---:|---:|---:|
| 历史 MiT-B1（未在本队列重跑） | 0.868519 | 0.777147 | 0.818239 | 0.011347 |
| smt_tiny | 0.838051 | 0.616337 | 0.829471 | 0.015882 |
| pvtv2_b2 | 0.841404 | 0.642827 | 0.808552 | 0.018489 |
| transnext_micro | 0.876935 | 0.796859 | 0.833272 | 0.011238 |
| p2t_base | 0.824883 | 0.590609 | 0.799573 | 0.025792 |

历史 MiT 对照来源：[固定提交 comparison.json](https://github.com/sanwiches/SBA-Net/blob/d35a53bc91e5111f4bb834b1e01c09a1feee74d9/docs/d1/results_20261209/evaluation/R1/comparison.json)。它不是本轮同条件重跑结果。TransNeXt-Micro 对该历史参照九项方向均改善，S 增加 0.00841529，wF 增加 0.01971211（约 1.97 个百分点），MAE 减少 0.00010986。MAE 差异很小，需要配对逐图误差和重复种子验证。

SMT 与 PVTv2 的 ≤1% 图级前景组分别为 217 张，平均 IoU 为 0.69189078 / 0.67998818，低召回（<0.5）为 5 / 16 张。TransNeXt、P2T 的分组记录尚待取得，不能据整体分数宣称小实例分割已改善。

空 GT 组的 IoU 与 recall 应为 N/A。当前评分脚本以分母下限 1 将它们记为 0，因此 empty.low_recall_count=18 不表示漏检。SMT/PVTv2 空 GT 的误报像素合计为 10/0。该分组逻辑与 PySODMetrics 九项计算独立。

固定实验配置为 seed10、352×352、真实 batch4、80 轮、公共解码路径激活重计算、cuDNN benchmark=False、物理 GPU7 共享和19 GiB分配器预算。实际四组数据/源码/权重指纹仍需通过 resolved.json、complete.json 和训练日志核对。PKINet-S 未进入本次队列，官方预训练权重待补齐。

下一步取得四组 metrics.json、test600.csv、resolved.json、complete.json、epochs.jsonl、train.log，核对完整性和一致性，修正空 GT 统计解释，再比较 TransNeXt 与基线的小前景召回、误报和个例。单次训练还不足以确认稳定收益；同设置 MiT 对照及多种子复核为后续实验。
