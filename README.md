Swin-S2 + NAMLab 独立实验

本目录由已经核验的S1与NAMLab源码快照组成。S1的Swin-Tiny、VGG浅层stem、BAM/DAS/解码器、原始边界监督保持不变，新增NAMLab附加监督。

固定配方：L_S2=L_S1+0.10*L_coarse+0.15*L_middle+0.25*L_fine。原始损失系数为1；每层附加BCE仅在原涂鸦之外的有效扩展像素上归一化，空掩码为0且不重分配权重。混合前背景或无种子的区域不扩展。标签、掩码最近邻缩放，复用原有同一次水平翻转。

固定比较条件：352输入，batch4，训练1400张，80轮，seed10，Adam lr1e-4/weight_decay5e-4；epoch20完成后开始逐轮gamma0.9调度。目标评价固定epoch80的600张测试集，不按测试集挑选权重。S2从与S1相同的ImageNet初始化方案开始；不从S1第80轮权重继续训练。历史S1未记录初始全模型哈希，不能声称已证明两者历史初值逐字节相同。

当前包只提供环境准备和真实单批次前向/反向检查，不含正式训练入口。检查不调用Trainer构造器或run，不执行optimizer.step，不保存训练权重。检查中BN缓冲区可能在一次性进程里变化，不用于未来正式训练。

独立资源：envs/swin_s2_namlab 由S1 Conda环境离线以--copy克隆；assets/weights、frozen_supervision/boundary和cache/region_targets是经指纹核对的物理副本。数据图像/涂鸦/gray与均值方差文件保持原路径只读访问。

运行检查：
./envs/swin_s2_namlab/bin/python -I -B run_s2_check.py
可用--gpu 2/3/4/5指定候选；仍需满足两次轻量查询均空闲、无计算进程及至少23000MiB空闲。GPU1禁止。选中后按GPU UUID限制可见设备，worker在初始化CUDA前再次检查。没有合适GPU时退出并留下报告。

源码分支：exp/swin-s2-namlab-20261205
personal fetch：https://github.com/sanwiches/SBA-Net.git
personal push：git@github-sbanet:sanwiches/SBA-Net.git
安装与检查阶段不访问GitHub。通过检查并审阅结果后，才使用独立同步入口。数据、环境、缓存和权重均禁止入Git。

源码来源：ZhouHuang23/SBA-Net及本用户已审计的Swin-S1/NAMLab实验，见provenance/source_origins.json。保留了原源码注释与引用。
