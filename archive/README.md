# D2：训练审计与评价准备（2026-12-10）

**已验证训练正常完成；600 张测试评价尚待服务器运行。当前不能判断 NAMLab 是否改善 S1。**

## 来源与实验对应

- 训练源码：`22b97446c7592069e0f0350ab28c3adf36c2b512`，分支 `exp/swin-s2-namlab-20261205`。
- 训练记录：[固定结果快照](https://github.com/sanwiches/SBA-Net/tree/6d79d1711ffc72d3e62c52299d7459c67a47579b)。本报告读取其 epochs.json、summary.json、protocol.json 和 checkpoints.json。
- Run：`train_20261209T125540Z_f1eb783a`。骨干为 Swin-Tiny + VGG 浅层 stem，加入 NAMLab 区域扩展监督。
- 区域损失权重为粗/中/细 `[0.10, 0.15, 0.25]`，原始 SBA 损失系数为 1。
- 这不是 NoCoarse 对照 `[0, 0.15, 0.35]`，没有归入该组的结果。

## 训练评价

| 项目 | 核验结果 |
| --- | --- |
| 训练完成 | 80/80 epochs，28,000 次优化器更新 |
| 每轮覆盖 | 1,400 张，350 batches，batch=4 |
| 数值记录 | 全 80 轮 all_losses_gradients_finite=true |
| 首轮总损失均值 | 1.35932048 |
| 末轮总损失均值 | 0.08518269 |
| 首末轮总损失下降 | 93.73% |
| 末轮原始损失 / 区域辅助损失 | 0.06092321 / 0.02425947 |
| 末轮最后一批总损失 | 0.04321018（与轮均值区别） |
| 训练墙钟时间 | 5.996 小时 |
| GPU 峰值分配 | 21150.6 MiB |
| 实际末轮学习率 | 1.7970103e-07 |
| 正式测试状态 | evaluation_run=false，evaluation_metrics=null |

![训练损失、学习率和每轮耗时](figures/training_audit.png)

训练后期损失下降趋缓，未在这些记录中观察到数值发散。训练损失包含区域辅助项，不能直接与 S1 总损失作性能比较；没有验证/测试曲线，不能据此判定泛化、过拟合或细长结构修复。

固定使用 `80-ckpt.pth`，SHA256：

`6a1a77a6d1a01928e7e8343ab3d3e003e08bbe4163065ee819d9c97256979666`

## 正式评价与可视化协议

1. 固定第 80 轮，不通过测试分数挑 checkpoint。核验完整训练状态、源码指纹和 checkpoint SHA256。
2. test.txt 与 image/GT 必须严格配对 600 张；与 train.txt 的 1,400 张无交集。
3. 输入遵循已保存预处理：OpenCV RGB、/255、S-EOR mean/std、352×352；原分辨率 logits 双线性恢复后 sigmoid，保存 uint8 PNG，不做逐图 min-max、TTA 或后处理。
4. 正式九指标使用已有 PySODMetrics 1.6.2、normalize=True，与历史 S1 报告一致；GT 为 Pillow L 后 >127。库内部归一化与保存前未拉伸是不同阶段。
5. 单独用保存概率/255、阈值0.5统计逐图 IoU、Recall、FP/FN、前景/背景条件误差和空 GT 误报；不把原尺度 MAE 混为正式 MAE。
6. 在相同原图和 GT 上复算已保存 S1/VGG 预测；有多份候选则要求显式路径。缺少对照时只输出 D2，自行标记对照未完成。
7. 生成历史问题案例、固定随机12例和自动成功/失败候选，保留原始灰度尺度；报告自动图尚待人工语义复核。
8. 仅将报告、CSV、指标JSON、来源索引及展示图推送独立 results 分支；完整预测、数据和checkpoint仍留在服务器。

## 已有参照与结论边界

历史 [S1 可视化复核](https://github.com/sanwiches/SBA-Net/blob/9ef722855df0535b0b560435ea451cda4c38f7c2/docs/visualization/swintiny_s1_20261205/README.md)记录：S1 的 S-measure≈0.7591、wF≈0.4681、Fmax≈0.7078、Emax≈0.8662、MAE≈0.03373。它是本次必须对照的骨干基线；VGG 也应保留作退化恢复程度参照。
上述数字来自历史报告且已四舍五入，**不填充 D2 指标，也不代替本次配对复算**。本次完成的是训练审计图与评价工具；尚未读取实验室服务器 checkpoint 字节、执行600图推理或观察D2预测。

下一步：服务器运行后台评价命令，核对 metrics.json 与 S1 同图变化，人工查看河道/飞机/错位定位/空GT案例，再形成研究结论。
