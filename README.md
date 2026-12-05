# SBA-Net-NAMLab 独立实验线

本分支从已修正复现ef0a107派生，原始基线与历史记录保留。本机独立目录SBA-Net-NAMLab，GitHub使用个人SBA-Net仓库的独立exp/namlab-region-20261204分支。

先读[状态核查](docs/namlab/20261204/STATE_AUDIT.md)与[实验方案](docs/namlab/20261204/EXPERIMENT_PLAN.md)。原core/model/config字节保持不变。区域标签元数据、固定训练图、真实batch4零更新检查及B1/R1各三步更新均已验收。

[正式80轮入口](docs/namlab/FORMAL_TRAINING.md)已实现并完成本地验证，默认只打印方案。服务器执行 `--start --gpu auto --sync-results` 后，从相同新初态先训练B1、再训练R1，各80轮/28000次更新，固定第80轮评价。结果摘要在独立results分支同步。正式训练尚待服务器启动与回传，尚无NAMLab正式SOD指标。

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
