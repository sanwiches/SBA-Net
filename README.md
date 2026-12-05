# D1：MiT-B1 + SpatialPath + NAMLab 区域损失

2026-12-05：用户已明确保留已有 MiT-B1＋SpatialPath，仅增加 NAMLab 区域辅助损失。
本分支从 NAMLab 已验证实现 `67c0ccf` 派生；继承的 `core/`、`config/`、`model/`、`namlab/` 无内容改动。

**当前状态：B1/R1真实batch4零更新验收均通过；真实MiT源码已按回传包逐文件核验并归档。未启动正式训练，没有D1新评价指标。**
详见 [真实验收记录](docs/d1/REAL_BATCH_VERIFIED.md)。服务器归档已确认成功且工作区干净；另行决定启动长训练时使用 [后台配对启动器](docs/d1/PAIRED_TRAINING.md)。

- [审计与最小改动方案](docs/d1/AUDIT.md)
- [服务器准备、检查、训练与评价命令](docs/d1/SERVER.md)
- [变更与验证边界](docs/d1/CHANGELOG.md)
- [本地检查记录](records/d1/local_validation.json)
- [大文件路径与 SHA256](records/d1/assets.json)

## 实验合同

| 组 | 网络 | 损失 |
| --- | --- | --- |
| B1 | 用户已有 MiT-B1 + SpatialPath | 原边界 + 原涂鸦 + 原 0.3 平滑 + 原 LSC |
| R1 | 同 B1 | B1 + 0.10 L粗 + 0.15 L中 + 0.25 L细 |

原始涂鸦权重保持 1；区域只传播纯 FG 或纯 BG 种子，冲突/无种子忽略；排除原始涂鸦像素，空项可反传零且不重新分配权重。
复用已经审阅的 1400 份区域缓存，训练不读取 dense GT，不重生成 CAM/边界库。
两组均从同一 ImageNet 初始化重新开始，不续训旧 SOD checkpoint。
固定 seed10、352、batch4、Adam 1e-4 / weight_decay5e-4、80轮、固定第80轮。
保留原调度器从第20轮保存块内才 step 的行为；保留 benchmark=True / deterministic=False，不承诺跨硬件逐位复现。

## 入口与环境

`run_d1.py` 默认 check；`--mode plan` 无需 torch/GPU，`--mode check` 只跑一个真实 batch，禁止优化器更新。
`d1.prepare --apply` 从现有服务器 MiT 项目采集 Python 模型源文件到独立 `vendor/mit_source`，逐文件 SHA256 留证；原项目只读。
`d1.setup_environment --apply` 复用历史 MiT 环境的已验证复制过程，建立独立 Python3.8 及依赖副本，不安装/升级原环境。
本地 `.venv-check` 为已创建的独立 Python3.10 标准库检查环境；CPU 张量测试读取已有 Python3.11/PyTorch2.8 环境，未安装或修改其中依赖。
它们均不等同于待服务器创建的 GPU 训练环境。

所有新 run 写入 `runs/d1/类型_UTC时间_随机码`。同项目互斥锁拒绝重入；异常退出留下的锁需核对 PID 后处理。
只接受显式单个 GPU UUID，保留历史排除物理2的规则，检查空闲显存与进程；不终止其他进程。

正式训练须使用已提交的干净源码、通过对应 check 报告；R1 还须提供已完成 B1 报告，核对初态、实现、输入、环境与每轮数据/增强顺序。
长训练需用户明确授权，本次没有执行。

## 评价和归档

`evaluate_d1.py` 分 infer / score / compare。推理保持原尺寸 logits 双线性缩放后 sigmoid、乘255再 uint8 截断，无推理端 min-max/多尺度/翻转。
评分使用原已验证 Python3.10/PySODMetrics1.6.2 评价环境；先复算历史基线九指标，绝对误差不超过1e-9才评分。
GT 为 Pillow L 后 >127；指标使用 normalize=True；原始600张输入及GT聚合哈希必须完全一致。
`d1.record_results` 只归档小型配置/指标/摘要，记录 checkpoint 路径、大小与 SHA256；数据、权重、缓存、全量预测和环境不进入普通 Git。

继承的 `docs/namlab/20261204` 记录此前 VGG＋NAMLab 实验；其中“不合并骨干实验”等是旧实验范围，本 D1 按本次用户确认开展新的组合，旧分支和历史结果保留。
