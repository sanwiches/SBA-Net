# 服务器独立 CAM 实验目录建立回报

日期：2026-12-04（Asia/Shanghai）。证据来自用户执行并粘贴的命令和 JSON；本会话没有直接连接服务器。

## 建立结果

`/home/data2/XintongHu/SBA-Net-NAMLab-CAM` 已存在，实际 Git 根、git_dir 和 common_dir 表明它拥有独立 .git。分支为 `experiment/namlab-pseudolabel-20261204`，HEAD 为 `f336b1bd95bdb2c1e81f47ddfcb6887d122b6c7d`，状态干净，origin 指向个人 SSH 远程。

用户命令中的固定提交校验和核心源码 diff 已继续执行到完整审计输出；报告 errors 为空。此次只在新 clone 建立 ignored results/ 并写审计报告，没有训练或重生成标签。

## 基线完整性与历史产物

原项目仍在 `repro/s-eor-linux-fix-20261202` / `647c1fbdfb0459cde758c45e8429a10aef0728f1`，九个修复文件仍作为相对作者提交的未提交改动保留。审计的 14 个关键源码/配置文件全部与冻结归档 ef0a107 **逐字节一致**。source_diff 中的其他条目全部是历史 pycache 文件，不是运行源码差异；不因此清理原项目。

以下服务器现场 SHA256 与历史归档完全一致：

| 产物 | SHA256 |
| --- | --- |
| 80-ckpt.pth，258996591 字节 | a34fe231b8bc792898086b50c381f58d7c12f3a2824726b02167fc32a7986515 |
| 正式 metrics.json，313 字节 | b705a7b484f03bf1d8b4df0398878d5d0d6b7f58b4c9e7df48b99d5c86c8fafb |
| train.log，3552718 字节 | e1bb75544a4246d26c69d586a8c2b88a08ce75c2f9685f9f502ea94f9307b665 |

这验证了现有文件身份，没有重新计算指标，也不能反向证明旧训练时的每个源码字节。

## 迁移后具体问题

旧预处理入口中的 GeleNet/train、mean/std、CAM 权重和旧 CAM 目录均不存在；GeleNet/experiments 本身仍存在。旧路径并非仍然可用，不能直接运行旧启动器。保留归档源码，通过本轮独立配置绑定真实输入。

同级区域实验的固定提交 2e72320 内已有数据和边界输入锁，提供迁移后位于 SBA-Net/datasets 与 SBA-Net/results 下的路径；该记录可作为候选依据，仍须在本轮重新核对。区域库 namlab_eorrssd_tuned_20261119/regions 的 1400 个文件只证明候选数量，尚不证明 MAT 内容、坐标和层级正确。

本次报告还显示同级 SBA-Net-NAMLab（独立辅助损失实验）和 SBA-Net_NESSBoundary（另一路 worktree）已经存在。本轮没有修改它们，不引入其网络、损失或边界策略。

## 下一阶段

运行本轮小样本输入/层级检查，核对全部 1400 个 ID，在固定的 6 张训练图上检查原始标签、完整层级嵌套及可视化。暂不修改 CAM 数值，不生成新标签，不训练；具体融合公式仍未决定。

原始终端证据 49586 字节，SHA256 `f9f38118a782e9a6d018f6c9f349c3f503c47995ef241b693c0820a568bce551`；见 [原始终端回报](20261204-checkout-terminal.txt) 和 [提取的 JSON](20261204-checkout-report.json)。提取 JSON 经过重新排版，其 SHA256 不能当作服务器原始 report 文件 SHA256。
