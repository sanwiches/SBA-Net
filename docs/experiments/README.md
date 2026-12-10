# SBA-Net 七条实验线与当前 GitHub 结构

本页是默认分支上的统一导航。按“骨干替换／监督改动／组合实验”登记真实方法，完整模型、run、源码和checkpoint指纹优先于旧D1／D2、B1／R1名称。核对日期：2026-12-10（北京时间）。

## 当前结构图

```mermaid
flowchart TD
    B["公共基线：SBA-Net / VGG16"]
    M["骨干：MiT-B1 + SpatialPath"]
    S["骨干：Swin-Tiny + 浅层stem"]
    N["监督：NAMLab区域损失"]
    E["监督：NESS边界（位置待确认）"]
    C["预处理：NAMLab CAM候选"]
    MN["联合：MiT-B1 + NAMLab区域损失"]
    SN["联合：Swin + NAMLab区域损失"]
    NC["Swin子实验：NoCoarse权重转移"]
    B --> M
    B --> S
    B --> N
    B --> E
    B --> C
    M --> MN
    N --> MN
    S --> SN
    N --> SN
    SN --> NC
```

图中连线表示实验方法的组合关系，不表示Git提交继承。NESS边界与CAM候选均未在此登记为已有正式训练收益。

## 七条线的统一入口

| 实验线 | 实际改动 | 已核实状态 | 详细说明 |
| --- | --- | --- | --- |
| 更换骨干为 MiT-B1 线 | 保留SBA解码器与原损失，研究骨干组合替换 | 早期80轮／600图；7/9指标改善 | [进入](backbone-mitb1.md) |
| 更换骨干为 Swin 线 | 保留SBA解码器与原损失，研究Swin骨干组合 | 80轮／600图；9项退化 | [进入](backbone-swin.md) |
| 损失函数引入 NAMLab 区域监督线 | 将涂鸦扩展为区域辅助目标，新增masked BCE，不改CAM生成 | VGG严格配对80轮／600图；9项退化 | [进入](namlab-region-loss.md) |
| 边界用 NESS 线 | NESS风格NAMLab边界先验与边界监督迁移 | 当前远端未检出，位置与结果待补 | [进入](ness-boundary.md) |
| CAM 引入 NAMLab 线 | CAM、CRF与区域候选的标签生成诊断，不是区域辅助损失 | 已归档诊断与候选预览；无已核实新主网指标 | [进入](namlab-cam.md) |
| MiT-B1 线加入 NAMLab 区域损失线 | 在MiT组合内建立B1/R1严格配对，新增区域辅助损失 | 严格配对80轮／600图；9项退化 | [进入](mitb1-namlab-region-loss.md) |
| Swin 线加入 NAMLab 区域损失线 | Swin组合加入区域损失，NoCoarse是本线下的权重消融 | S2已完成；NoCoarse快照20/80轮，尚未评价 | [进入](swin-namlab-region-loss.md) |

## 先看哪一份结果

| 需要回答的问题 | 使用的结果 | 不应混用的记录 |
| --- | --- | --- |
| MiT骨干替换是否改善历史基线？ | 早期MiT `train_isolated_20261204_140430_7eaa61a6` 对VGG历史基线 | 联合线新配对B1 |
| VGG加区域损失是否有效？ | VGG的配对B1／R1 | 文件中曾误写MiT的旧说明 |
| MiT加区域损失是否有效？ | MiT独立配对B1／R1 | VGG B1／R1、早期MiTrun、Swin S2 |
| Swin加区域损失是否有效？ | Swin S1与S2同图评分 | MiT结果或尚未完成的NoCoarse |
| NESS或CAM改动是否有效？ | 各自迁移代码、训练完成和正式评价证据 | 作者论文分数、继承的旧基线指标、候选预览 |

## 旧编号、过期说明与评价口径

- `B1/R1`在每条配对线内分别表示对照／区域监督，不能仅凭B1认定MiT-B1。
- `D1`旧归档对应MiT联合线；`S2/D2`在当前Sw​​in归档里对应Swin联合线。后续交流先使用完整线名。
- 某些分支首页仍有“未启动”旧状态；请查看带run及checkpoint指纹的训练完成记录与后续metrics。历史文件不覆盖，以保留原始追溯链。
- 三层NAMLab是同一显著图上的辅助损失，不是新增三个预测分支；区域扩展伪标签不是训练dense GT。
- 正式PySODMetrics 1.6.2归一化指标与保存灰度/255的原尺度诊断分开解释。不同run、阈值和GT读取方式须核对，不能只比较同名MAE。

## 当前16个远端分支的归属

此表只反映本次读取的分支快照。分支内含有继承文件，不意味着继承的每个实验都在该分支重新执行。

| 分支 | 归属／用途 | 核对快照 |
| --- | --- | --- |
| [analysis/mitb1-baseline-visualization-20261205](https://github.com/sanwiches/SBA-Net/tree/analysis/mitb1-baseline-visualization-20261205) | backbone-mitb1 | [fe7a343](https://github.com/sanwiches/SBA-Net/commit/fe7a3439071aae448da7068e895d2d6b32686c9d) |
| [analysis/s-eor-baseline-visualization-20261204](https://github.com/sanwiches/SBA-Net/tree/analysis/s-eor-baseline-visualization-20261204) | 公共基线诊断 | [0a92946](https://github.com/sanwiches/SBA-Net/commit/0a92946fb02a0bbe47c0accf4d246899da6cb96a) |
| [analysis/swin-s2-evaluation-20261210](https://github.com/sanwiches/SBA-Net/tree/analysis/swin-s2-evaluation-20261210) | swin-namlab-region-loss；评价工具 | [ec22ecd](https://github.com/sanwiches/SBA-Net/commit/ec22ecd2e03fcdf31c71a76520c9a7e00b2a74d4) |
| [analysis/swintiny-s1-visualization-20261205](https://github.com/sanwiches/SBA-Net/tree/analysis/swintiny-s1-visualization-20261205) | backbone-swin | [9ef7228](https://github.com/sanwiches/SBA-Net/commit/9ef722855df0535b0b560435ea451cda4c38f7c2) |
| [exp/mitb1-namlab-region-20261205](https://github.com/sanwiches/SBA-Net/tree/exp/mitb1-namlab-region-20261205) | mitb1-namlab-region-loss | [d35a53b](https://github.com/sanwiches/SBA-Net/commit/d35a53bc91e5111f4bb834b1e01c09a1feee74d9) |
| [exp/namlab-region-20261204](https://github.com/sanwiches/SBA-Net/tree/exp/namlab-region-20261204) | namlab-region-loss | [a6f2a0d](https://github.com/sanwiches/SBA-Net/commit/a6f2a0d1c861fb4c4576be534f42473f1f4d8942) |
| [exp/swin-s2-namlab-20261205](https://github.com/sanwiches/SBA-Net/tree/exp/swin-s2-namlab-20261205) | swin-namlab-region-loss | [22b9744](https://github.com/sanwiches/SBA-Net/commit/22b97446c7592069e0f0350ab28c3adf36c2b512) |
| [exp/swin-s2-nocoarse-20261209](https://github.com/sanwiches/SBA-Net/tree/exp/swin-s2-nocoarse-20261209) | swin-namlab-region-loss／NoCoarse | [46a7a44](https://github.com/sanwiches/SBA-Net/commit/46a7a4477e303e1f461a987c7faed5cd34d4b9f9) |
| [experiment/namlab-pseudolabel-20261204](https://github.com/sanwiches/SBA-Net/tree/experiment/namlab-pseudolabel-20261204) | namlab-cam | [9f73e42](https://github.com/sanwiches/SBA-Net/commit/9f73e420d465cac46d91ffe7f11e415aba1150b1) |
| [repro/s-eor-paper-corrected-baseline-20261203](https://github.com/sanwiches/SBA-Net/tree/repro/s-eor-paper-corrected-baseline-20261203) | 公共复现基线 | [ef0a107](https://github.com/sanwiches/SBA-Net/commit/ef0a10717683a2781c04c575b3ef1fd894b10829) |
| [results/d2-evaluation-test600_20261210T035825Z_ffad8620](https://github.com/sanwiches/SBA-Net/tree/results/d2-evaluation-test600_20261210T035825Z_ffad8620) | swin-namlab-region-loss | [ad5c1e6](https://github.com/sanwiches/SBA-Net/commit/ad5c1e628202b2e117152d06f110cfd621f6a2f3) |
| [results/namlab_train_pair_20261205T035828Z_8b758a0c](https://github.com/sanwiches/SBA-Net/tree/results/namlab_train_pair_20261205T035828Z_8b758a0c) | namlab-region-loss | [d02acd6](https://github.com/sanwiches/SBA-Net/commit/d02acd671c70eb41be44fa4683e44ac3a42c452f) |
| [results/namlab_training_visualization_20261209T121411Z_fd22c2f0](https://github.com/sanwiches/SBA-Net/tree/results/namlab_training_visualization_20261209T121411Z_fd22c2f0) | namlab-region-loss；共享监督诊断 | [a0de0dd](https://github.com/sanwiches/SBA-Net/commit/a0de0ddc63354aee8c23e5e863df4f9a9a4003cd) |
| [results/swin-s2-namlab-train_20261209T125540Z_f1eb783a](https://github.com/sanwiches/SBA-Net/tree/results/swin-s2-namlab-train_20261209T125540Z_f1eb783a) | swin-namlab-region-loss | [6d79d17](https://github.com/sanwiches/SBA-Net/commit/6d79d1711ffc72d3e62c52299d7459c67a47579b) |
| [results/swin-s2-nocoarse-train_20261210T030131Z_a18afbf9](https://github.com/sanwiches/SBA-Net/tree/results/swin-s2-nocoarse-train_20261210T030131Z_a18afbf9) | swin-namlab-region-loss／NoCoarse | [687adf0](https://github.com/sanwiches/SBA-Net/commit/687adf06d2dec228683617d484dbb2a42e069a1a) |
| [tools/namlab-visualization-20261209T195342](https://github.com/sanwiches/SBA-Net/tree/tools/namlab-visualization-20261209T195342) | 共享归档工具 | [5bb9fd5](https://github.com/sanwiches/SBA-Net/commit/5bb9fd559a110c96fd6f3a1511d10998dd01a3fa) |

## 导航维护方式

本次将说明集中到默认分支的`docs/experiments/`，首页README提供入口。冻结实验分支继续保留原源码和结果指纹；这次整理不修改模型、训练配置、损失或服务器任务。

新结果应在对应线补充：完整模型名、单一改动、source commit、run、训练状态、checkpoint SHA256、评价协议、metrics与可视化链接。MiT＋NESS和MiT去粗层等新组合在取得证据前登记为计划。

[机器可读实验登记表](experiment-registry.json)记录七条线的组合关系、指标来源与本次分支快照。它是快照索引，不替代服务器状态。
