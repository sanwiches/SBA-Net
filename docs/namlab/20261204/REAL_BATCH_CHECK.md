# 第三步：原损失与NAMLab辅助监督的真实batch4检查

入口tools/namlab/check_real_batch.py是check-only，无训练模式、无80轮运行或恢复分支。先更新独立SBA-Net-NAMLab分支，再使用已有sbanet_repro环境执行。原SBA-Net、GeleNet和其他骨干实验不改动。

## 数据接口

namlab/data.py通过继承原MyDataSet获取真实fetch4五项，保留原Normalize/Resize/ToTensor及gray计算。克隆读取前的NumPy状态，仅在隔离RandomState重放原来那一次randint(2)，据此翻转已准备的三个target/mask；校对全局随机状态确实只前进一次。标签读取不额外消耗全局随机流，不改原transform。每次取样校验原图/涂鸦/gray/边界和缓存哈希、层号、binary、尺寸及原始mask排除。

启动检查先重新校验1400缓存和全部冻结训练输入；不重新读取MAT或生成标签。原始预处理元数据须与收到的审阅包哈希相同。另用实际原loader对0046、0467、0736、1034分别检查两种翻转，五项逐tensor相同、随机状态相同；空涂鸦图不补标签，1034沿用10/20/30。DataLoader采用独立seed10生成器、batch4、352、num_workers0，B1/R1将共享这一新入口约定；它不是旧B0随机轨迹的逐位重放。

## 原损失和辅助项

原core/model/config全部41份文件不改。namlab/losses.py仅在固定原Trainer源码哈希吻合时解析其loss计算段，从img_size到最终loss保留原AST语句，只跳过已有外部forward，封装为返回各损失分量的函数。因此保留边界BCE形式、原始涂鸦归一化、0.3平滑和LSC的实际运算顺序；不手写替换一份近似损失。

权威参考通过原Trainer.__new__构造仅含所需字段的临时对象，调用原_Trainer__train一次；不调用原构造器或run，因此没有递归目录清理、SummaryWriter目录写入或多轮训练。参考阶段只做一次真实模型forward，原GradScaler的backward/step被捕获，不更新参数。新计算使用同一份原始输出，逐项比较关闭辅助时的loss数值与边界/sal logits梯度，再增加0.10/0.15/0.25辅助BCE并执行真实GradScaler.backward与unscale。optimizer.step被禁止，之后逐参数与初始CPU快照对比。

每项辅助BCE按该batch本项有效像素归一化；空项返回可反传0、不重分配权重。原涂鸦系数保持1。核对配置与已冻结configs/namlab/region_additive.json完全匹配，并记录其SHA256。

## 模型、权重和GPU

使用原SSBANet_Vgg16和原VGG16-BN ImageNet权重，不载入80轮SOD权重。只找已有vgg16_bn-6c64b313.pth缓存，记录路径/哈希并检查feature tensor键、尺寸和有限性；旧权重缺少BN计数器时按原_vgg保留默认0。找不到缓存即停止，支持--pretrained显式路径；禁止自动下载。需要时仅在本进程补torchvision.models.utils到torch.hub的兼容别名，不改库或模型文件。

auto模式保留已设置的CUDA_VISIBLE_DEVICES约束；未设置时读取nvidia-smi，默认只考虑空闲至少12000MiB的GPU，按空闲内存排序。每候选在隔离子进程进行小矩阵CUDA检查，失败换下一张，不重置显卡。随后单独子进程只暴露通过的一张卡，原BEM中的.cuda()保持同一设备。没有空闲/健康候选时停止并保留报告；显存门槛不保证batch4一定不OOM。

模型初始完整state_dict哈希、所有输入/缓存、实际batch ID、翻转、GPU/torch/NumPy、cuDNN设置和分量损失都记录。BatchNorm运行buffer可在一次train-mode forward改变，明确记录；全部learnable parameters必须不变，不保存模型checkpoint。原默认benchmark=True/deterministic=False保持并报告，不承诺跨硬件逐位复现。

## 验收与回传

成功应出现BASELINE_VALUE_AND_LOGIT_GRADIENTS: PASS、REGION_AUXILIARY_GRADIENT: PASS、OPTIMIZER_UPDATES: 0 | LEARNABLE_PARAMETERS_UNCHANGED: PASS、REAL_NAMLAB_BATCH_CHECK: PASS、TRAINING_STARTED: NO。输出到全新runs/check_时间戳_随机码，旧目录不复用。结果包含resolved.json、batch_check.json、gpu_selection.json、git_states.json、status.json、runtime_environment.json、import_compatibility.json，并自动打成batch_check_review.zip，打印RETURN_REVIEW_ZIP供回传。

失败保留failure.json或launcher_failure.json；不降batch、不换权重、不自动续跑训练。GPU/真实模型/完整原损失尚须这一步验证。

## 本地验证边界

已用现成PyTorch2.8环境完成26项检查：25通过，1项因无OpenCV跳过。测试覆盖两种flip的五项和随机状态相同、输入/缓存损坏拒绝、原mask不重叠、额外随机draw拒绝、空/极端BCE、无空项重分配、实际原私有方法参考包装器与原AST损失的数值/梯度一致、构造器不调用、BN旧权重计数器兼容和GPU列表过滤。CPU等价测试用轻量可微smooth/LSC夹具，不代表已在本机运行真实SBA-Net、S-EOR或CUDA。本次仅准备并提交检查入口，正式训练仍未开始。

## 首次服务器导入失败后的兼容更新

check_20261204T124206Z_428fbc84通过7002份哈希后在旧TensorBoard导入处失败，未进入模型检查。修复和验证范围见[旧环境兼容记录](LEGACY_ENV_FIX.md)。更新后仍是同一个零更新检查协议，需创建新run重跑，旧失败保留。
