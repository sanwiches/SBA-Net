# D2 Swin + NAMLab：粗层权重转移至细层

以 `exp/swin-s2-namlab-20261205` 的 `22b97446c7592069e0f0350ab28c3adf36c2b512` 为基础建立独立实验，仅改变 NAMLab 区域监督权重。

| 损失项 | 原 D2/S2 | 本次对照 |
|---|---:|---:|
| 原始 SBA-Net/Swin 损失 | 1.00 | 1.00 |
| 粗层区域 BCE | 0.10 | 0.00 |
| 中层区域 BCE | 0.15 | 0.15 |
| 细层区域 BCE | 0.25 | 0.35 |

公式：`L = L_original + 0.15 * L_middle + 0.35 * L_fine`。

三层缓存保持原样以维持相同的数据和增强流程；粗层的训练贡献为零。沿用每张图实际可用层数的四分位层级，不把所有图片强制改成固定 15/30/45 层。空区域不重新分配权重，原始涂鸦、BLG 边界、主网络和缓存传播规则均沿用 D2。

## 一次启动

服务器独立目录：`/home/data2/XintongHu/SBA-Net-Swin-S2-NAMLab-NoCoarse`。
分支：`exp/swin-s2-nocoarse-20261209`。

在已检出的新目录运行 `/usr/bin/python3 -B run_nocoarse.py start`。管理进程脱离终端后台运行，依次完成：

1. 等待原 D2 的 80 轮完成，不停止或重启原任务。
2. 核验父提交、模型/损失/数据指纹，物理复制区域缓存、边界和预训练权重，离线克隆 D2 私有 Conda 环境。
3. 在新环境运行 CPU 数值测试；提交环境位置等小型来源记录。
4. 等待物理 GPU2–5 中一张满足空闲、无计算进程、至少 23000 MiB 空余的显卡。禁止 GPU1。
5. 用新权重执行真实 B=4 前向/反向，检查粗层标签变化不影响损失和梯度；优化器更新为零。初始模型指纹须与父实验一致。
6. 从相同 ImageNet 初始化全新训练 80 轮、28000 次 Adam 更新；固定第 80 轮供后续评价。
7. 对照两次运行每轮 ID/翻转序列及学习率，归档初始化、checkpoint SHA256 与训练摘要到独立 results 分支。

用 `/usr/bin/python3 -B run_nocoarse.py status` 查看排队或训练状态。重复 `start` 会显示已有任务，不启动第二次训练。日志路径由启动命令打印；异常时保留现场，不从已有部分权重静默续训。

若旧管理进程已退出，且失败回执明确为启动前 GPU 不再空闲、优化器更新为零，可运行 `/usr/bin/python3 -B run_nocoarse.py start --retry-failed` 创建新的排队流程。原失败日志保留，重跑当前提交的真实批次验收；已有训练更新或其他失败不适用。排队期间再次发生同类零更新 GPU 退出时会自动重新等待。

## 沿用的协议

Swin-Tiny + VGG 浅层 stem、原有 BAM/DAS/解码器和边界监督；352×352，batch=4，seed=10，1400 张训练图，80 epochs，Adam lr=1e-4、weight_decay=5e-4。第 20–80 轮先保存再执行 gamma=0.9 调度。保留父实验 cuDNN 配置；不承诺不同 GPU 的训练逐位确定性。

保留完整训练日志与第 20–80 轮 checkpoint。检查点、数据、预测图和环境不作为普通 Git 文件上传。源码启动前同步，训练摘要在第 20/40/60/80 轮及结束时同步；网络失败记录为 `failed_pending_retry`，可用 `control_s2_training.py results-sync` 重试。

此入口只安排训练，不执行测试集选模或自动评价。正式 SOD 指标尚未生成。`provenance/accepted_batch_check.json` 及其余历史文档属于父实验来源证据，本次运行必须另外生成 `runs/accepted_nocoarse_check.json` 才能训练。

## 当前验证范围

开发工作区通过 14 项 CPU 流程检查及全部 Python 语法检查。该工作区没有 PyTorch/GPU，CPU 数值测试和真实 GPU 检查由上述服务器脚本在训练前强制执行；当前未启动或完成本次服务器训练。

原始源码来源：ZhouHuang23/SBA-Net、用户的 Swin-S1/S2 与 NAMLab 实验，详见继承的 `provenance/source_origins.json`。
