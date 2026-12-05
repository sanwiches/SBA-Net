# 固定版本源码审计

日期：2026-12-04。以下是已读取的公开源码与历史记录，不是服务器现场检查。

## SBA-Net

仓库：https://github.com/sanwiches/SBA-Net

基线：`ef0a10717683a2781c04c575b3ef1fd894b10829`；Git tree：`5c06a1bf7b79e3d0ab8f959ce8306a3d19197777`。

| 文件 | Git blob SHA | 已核实行为 |
| --- | --- | --- |
| `core/train/make_cam.py` | `0e63de11ce51ee128b8eaf5b366ed405cb1028ac` | CAM 仅保留正类别；逐通道最大值归一化；输出 keys/cam/high_res/is_background；背景跳过推理 |
| `core/train/make_boundary_label.py` | `59ee2e37475952b7562d2112914df01c263bc2cb` | 双阈值、CRF、组合 conf、显著性二分类映射，随后窗口统计生成边界标签 |
| `core/data/data_loader_fetch2.py` | `3582ec2f2369a9eee624bc59cc38b7f57434ec51` | CAM 类别仍为 17 维；train.txt 与图像 ID 对齐；类别数组长度/维度检查不能独自证明顺序正确 |
| `core/data/data_loader_fetch4.py` | `d4d491934cbce346dd604aba1bffe1e61dfc491b` | 通过 SBANET_BOUNDARY_DIR 读取边界标签；涂鸦 1/2 转换为前景/背景有效监督 |
| `core/train/trainer_SSBANet.py` | `053c017966b5a5ea13ad95029c1f6c34ce248d62` | 0/50 监督非边界；100/150 监督边界；200 不进入这几种边界监督掩码 |
| `tools/run_full_prep_s_eor_normfix_tf030.py` | `e99ea0698f3242af738f432ad6d9633c974b999c` | 前/背景阈值 .30/.07，窗口 13，theta_scale .30，theta_diff .10；硬编码旧 GeleNet 路径和 GPU 1 |
| `tools/run_boundary_s_eor_tf030.py` | `08d8ca53ff972434618d18a357a56102bdb05438` | 复用已有 CAM，只生成边界；也有旧 GeleNet 路径 |

标签空间必须分开：

| 阶段 | 数值 | 语义 |
| --- | --- | --- |
| 原始涂鸦 | 1 / 2 | 前景 / 背景种子；其他原始值需现场统计，不能仅由代码推断全数据值域 |
| conf | 0 / 1 / 255 | 背景 / 显著前景 / 不确定 |
| boundary_label | 0 / 50 / 100 / 150 / 200 | 背景内部 / 前景内部 / 前景类别间边界 / 前景背景边界 / 忽略 |
| NAMLab region id | 每层内部任意区域编号 | 没有前景/背景语义；不同层的同一编号不代表同一区域 |

二分类 conf 下，原代码的第二个前景类别比例通常为零，不应把 100 当作新目标类别或为追求五种编码齐全而人为生成。小分片的进度打印仍有 `len(databin)//20` 除零风险：实验工具须处理，但不修改冻结基线。

历史归档 `run_artifacts.json` 记录：最终权重 258996591 字节，SHA256 `a34fe231b8bc792898086b50c381f58d7c12f3a2824726b02167fc32a7986515`；正式指标文件 SHA256 `b705a7b484f03bf1d8b4df0398878d5d0d6b7f58b4c9e7df48b99d5c86c8fafb`。须在服务器重新核对存在性与实际哈希。

## NAMLab 官方实现

仓库：https://github.com/YunpingZheng/NAMLab

论文：Zheng, Yang, Sarem, *Hierarchical Image Segmentation Based on Nonsymmetry and Anti-Packing Pattern Representation Model*, IEEE TIP 30:2408–2421, 2021，DOI https://doi.org/10.1109/TIP.2021.3052359 。论文摘要：https://pubmed.ncbi.nlm.nih.gov/33493116/ 。已读摘要，IEEE 页面当前不能直接读取全文，故尚未完成公式逐项核对。

固定提交 `3da543a35dfedc09afc43d2ae1338a133d41790a`。`NAMLab.zip`：173045 字节，Git blob `9f13454398805e64d32c1cb75de37d4c9178ba07`，实测下载 SHA256 `106075db498a8e318d798a8a1de80306bac2504992a5d07aca8dcb5bcb41113f`。源码包本身不上传到本实验普通 Git，按固定 URL 和哈希取回。

已读 Linux `run_demo.cpp`、`run_dataset.cpp`、`CMakeLists.txt`、`NAM.cpp`、`NAM.h`、`scanning.cpp`、`removeRemnant.cpp`、`mergence.cpp` 和 `convertToMat.h` 的相关部分。

1. 算法先构建 Lab 区域，再逐步合并；官方默认 Lab 光源 D50。输入为 OpenCV 图像，不能将已 Normalize 的网络张量直接交给 NAMLab。
2. `saveHir=60` 控制保存时的区域数门槛；不能仅凭这个参数保证每张图恰好有 60 张分区，或把第 k 张硬解释为固定尺度。
3. `scanning.cpp:241-255` 在区域逐步减少过程中保存分区，区域编号从 1 开始；`removeRemnant.cpp:32-39` 也可能增加输出。以实际区域数、重复层与嵌套检查解释层级。
4. `convertToMat.h:19-22,29-40` 逆序保存为 MATLAB `segs` cell array，每个 cell 为 double 类型二维区域编号。逆序之后通常从粗到细，但必须用实测区域数和嵌套关系验证；不是 RGB 图、CAM 或语义标签。
5. **非方形图风险**：`convertToMat.h:25-36` 使用 M=rows、N=cols，却循环 j<N、i<M 并访问 map(j,i)、写 temp[i*M+j]。方形图可掩盖这个问题；非方形图存在越界风险。先用非对称标记测试形状/坐标，修正应单独记录补丁，并比较方形测试输出；禁止在读取后盲目转置/缩放来掩盖问题。
6. `run_demo.cpp:63-67` 的创建输出目录与实际写入路径依赖工作目录/输入目录；后续包装器必须显式指定实验输出，不能在原始数据目录写 Output。优先核对 `run_dataset` 的显式输出路径与失败检测。
7. 官方 CMake 依赖 OpenCV 和 MATLAB，使用 C++14、CMake >=3.15；当前电脑只做源码审计，未确认服务器编译环境。若改为其他序列化格式，须证明区域矩阵一致并记录独立补丁，不能默认为官方原版。

## 尚待确定

本地另有已推送的 `exp/namlab-region-20261204` / `c59c76820485c408c436e3f88d805ec53f7e4d34`。已阅读其 `EXPERIMENT_PLAN.md`、`STATE_AUDIT.md`、`region_additive.json` 和来源锁文件：方案明确向原 saliency loss 增加三项区域监督，不能直接当作本轮 CAM/Boundary 生成侧改造。本轮不应用其权重或层级选择规则；该目录与分支保留。其文档指向 GeleNet 的既有区域传播实现，可在后续 P1 中另行核查，但文档中的历史验证声明不替代本会话的源码检查。

服务器是否已有另一版 NAMLab、其来源/提交/参数/输出，论文全文的合并与尺度定义，以及从区域结构到 CAM 响应/语义边界监督的具体规则。当前只固定接口与验收条件；不提供未经验证的 CAM 数值融合公式，也不声称 NAMLab 能改善当前结果。

## 2026-12-05 CAM 空间响应待溯源

真实六图预览见 [候选审阅](candidate_review_20261205/REPORT.md)。三张飞机图的非零热点出现在图像上沿，与 FG 种子不重合；另两张原 CAM 全零。

本轮重新读取冻结 MyMakeCamDataSet、make_cam._work、CAM.infer 和 Normalize：默认单尺度返回 2×3×H×W，batch=1 后遍历最外轴得到 2×3×H×W，因此不能仅凭这段代码认定推理输入维度有误；多尺度另需单独审计，不在此次默认运行中。当前 Normalize 使用 RGB/255 后按 mean/std 标准化，最后转 float32。历史分类权重的训练环境/归一化配方仍未证明与当前相同。

冻结预处理启动器声明的 CKPT 是旧 GeleNet 路径；其当前存在性、同名迁移候选、文件 SHA256 和训练日志线索由新只读空间/来源工具核查。它不会加载未知 checkpoint 或执行模型构造。即使找到同名文件与当前 SHA，也不能自动证明它生成了旧 CAM；需要来源和训练配方证据。没有更换权重、重训分类器、改归一化或重写 CAM。

## 2026-12-05 已回收的空间与归一化线索

详见 [空间审阅](spatial_review_20261205/REPORT.md)。当前已在 SBA-Net/results 找到旧名分类权重候选，94,583,768 字节，SHA256 e62fdd0f903c0f189a902bf89e13c9216256364969da4766d5b495896e569b94；旧 GeleNet 声明路径不存在。保存 CAM 的历史权重绑定与训练配方仍未证明，不能用文件名替代来源验证。

实际 Git 对象核对确认 647c1fb 的 transform4cv2_fetch1.py 不先 /255（SHA256 e4b9c59069c2be55d8fc79e00ea31bd5ec6e6cf5c665d34cfb9b63b55602c736）；ef0a107 先 /255（SHA256 37400bf1fec00c66e63cd927ed5403ca6670e7c64bc20193cc5acef9fef1af1a）。这是两份实际源码的差异，不是对历史训练进程的还原结论。

下一轮只在内存从冻结骨干/CAM 类定义构造 CPU 模型，禁止初始化下载、严格加载同一完整权重，再配对执行两版 Normalize。原模型文件、步长、分类头、infer、flip、后处理与正式基线保持不变。该诊断不会把视觉更合理的配方自动升级成基线；协议见 CAM_REPLAY.md。
