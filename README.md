# SBA-Net-NAMLab 独立实验线

本分支从已修正复现ef0a107派生，原始基线与历史记录保留。本机独立目录SBA-Net-NAMLab，GitHub使用个人SBA-Net仓库的独立exp/namlab-region-20261204分支。

先读[状态核查](docs/namlab/20261204/STATE_AUDIT.md)与[实验方案](docs/namlab/20261204/EXPERIMENT_PLAN.md)。当前为迁移前审计和设计阶段，原core/model/config未改；configs/namlab仅是冻结设计，不是已可运行的训练配置。已收到并核对服务器审计、锁定训练输入；下一步执行[独立服务器准备与区域标签预检](docs/namlab/20261204/SERVER_PREPARE.md)。区域标签元数据和6张固定训练图已审阅；独立adapter与原损失已接到[零参数更新的真实batch4检查入口](docs/namlab/20261204/REAL_BATCH_CHECK.md)。真实模型/GPU的零更新验收已通过，下一步是[B1/R1各三步真实更新](docs/namlab/PAIRED_SMOKE.md)。正式80轮训练入口尚未开放。

---

## S-EOR 复现归档（2026-12-03）

当前分支保存用户已运行成功的代码。修改原因、运行证据、精确指标及限制见 [复现说明](docs/reproduction/20261203/README.md)。

# SBA-Net (ISPRS)

The repository for our paper "Scribble-based Boundary-aware Network for  Weakly Supervised Salient Object Detection in Remote Sensing Images".

## 1. Dataset

The dataset is available on [google drive](https://drive.google.com/file/d/1zvDiNNpZZbwIieSj6zaDIS2FCv6sDMqQ/view?usp=sharing).

## 2. Test Results

The test results on the dataset are available for download at [google drive](https://drive.google.com/file/d/1T9bpD5U9TCQcgN1TqhFtQWlKNrvBmamV/view?usp=sharing).

## 3. Evaluation

One-key evaluation is written in [MATLAB](https://github.com/DengPingFan/CODToolbox) code.
