# SBA-Net 遥感弱监督 SOD 实验导航

当前仓库按七条实验线整理：**MiT-B1骨干、Swin骨干、NAMLab区域损失、NESS边界、NAMLab CAM、MiT＋NAMLab区域损失、Swin＋NAMLab区域损失**。

**[查看当前GitHub结构图、分支归属与结果总览](docs/experiments/README.md#当前结构图)**

- [更换骨干为MiT-B1](docs/experiments/backbone-mitb1.md)；[更换骨干为Swin](docs/experiments/backbone-swin.md)。
- [NAMLab区域监督损失](docs/experiments/namlab-region-loss.md)；[NESS边界](docs/experiments/ness-boundary.md)；[CAM引入NAMLab](docs/experiments/namlab-cam.md)。
- [MiT-B1＋NAMLab区域损失](docs/experiments/mitb1-namlab-region-loss.md)；[Swin＋NAMLab区域损失及NoCoarse](docs/experiments/swin-namlab-region-loss.md)。

请按完整模型名、run和源码／权重指纹对应结果。旧D1／D2和B1／R1编号不能单独证明骨干身份。NESS边界的个人GitHub归档位置仍待确认；CAM候选预览和NoCoarse训练快照不等于已完成正式测试。

以下保留原复现分支与作者项目说明。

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
