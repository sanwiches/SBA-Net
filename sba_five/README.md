# SBA-Net 五骨干替换实验

本目录接入 SMT-Tiny、PVTv2-B2、PKINet-S、TransNeXt-Micro（TransNeXt-M）和 P2T-Base（P2T-B）。用户已授权使用物理 GPU 0–7 中任意空闲卡。启动器在每个串行任务前读取计算进程、显存和利用率，两次快照均满足无计算进程、已用显存不超过256 MiB、剩余显存至少22 GiB、利用率为0后，按UUID绑定一张卡。逻辑设备为cuda:0。

## 实验配方

| 项目 | 设置 |
|---|---|
| 训练 / 测试 | S-EOR 1400 / EORSSD 600，检查 ID、文件指纹和划分不重叠 |
| 输入、batch、种子 | 352×352、4、10 |
| 训练 | Adam，lr=1e-4，weight_decay=5e-4，80 轮 |
| 学习率 | 沿用原代码，从第20轮结束开始每轮乘0.9 |
| 数值 | FP32 前向与原训练损失，GradScaler，无 autocast |
| cuDNN | 共享 GPU 7 时 benchmark=False，空闲独占模式沿用 benchmark=True |
| 损失 | 原伪边界、部分交叉熵、0.3平滑项、LSC，额外区域权重为0 |
| 浅层与接口 | 共同 SpatialPath 生成1×及1/2特征，语义骨干输出1/4至1/32，深层融合成1/16 |
| 权重 | ImageNet-1K，逐个检查全部特征参数和缓冲区，缺失则停止 |
| 结果 | 最后完整轮次断点、固定第80轮权重、600张预测、九项指标、面积组统计 |

这组设置延续已归档的 MiT-B1 对照训练预算。适配器和解码器对各新候选使用独立且固定的初始化随机流。历史 MiT/VGG 已归档结果可作参考，跨运行种子、实现差异仍需在论文中说明。若要估计编码器的独立增益，可再以相同公共初始化重跑 MiT 对照。

## 当前权重可用情况

四个作者权重已在本地完整加载并通过352输入的接口检查。

| 骨干 | SHA256 |
|---|---|
| SMT-Tiny | 3e3d011c81b809f3d4934d04e8a7012247a45c9ba269a00a178ef53bcc3f84e8 |
| PVTv2-B2 | 1614415163a59a25b403cf0833d37f332208c90ba645685e138401db1f58d217 |
| TransNeXt-Micro | 18dbc88e9c1eb3b3f7801f91f61ef25db56a276a2ee85c4ae3e940c832410d8f |
| P2T-Base | 438da7b808f975fe90e90a4212dd4b9a0e1d555c995229c44bbcd5659d13e983 |

PKINet-S 作者 OneDrive 入口在本次下载中返回401/403。接入代码和原始随机初始化的接口检查已经准备，正式训练还需要作者的 **ImageNet-1K 300轮预训练 PKINet-S v1**。将该文件存为本目录的 assets/weights/pkinet_s.pth。作者入口为 https://github.com/PKINet/PKINet#pretrained-models 。verify.py 会检查全部特征权重，使用错误规格会停止。

## 上传后执行

将交付 ZIP 上传到 /home/data2/XintongHu/，以下命令创建独立目录。

~~~bash
cd /home/data2/XintongHu
mkdir SBA-five-backbones-20261213
unzip SBA_five_backbones_20261213.zip -d SBA-five-backbones-20261213
cd SBA-five-backbones-20261213/sba_five
~~~

先准备目前可下载的四组。bootstrap 会在独立 .venv 安装依赖、获取固定提交源码和官方权重，并运行 CPU 检查。优先复用之前 Python 3.8 / Torch 2.1.2+cu118 环境的解释器。若它不存在，可通过 BASE_PYTHON 指定已有 Python 3.8–3.11 的解释器。

~~~bash
set -o pipefail
bash bootstrap.sh smt_tiny pvtv2_b2 transnext_micro p2t_base 2>&1 | tee setup.log
~~~

确认 setup 最后四组均为 passed 后，执行真实训练批次的零更新梯度检查。

~~~bash
.venv/bin/python -u launch.py --models smt_tiny pvtv2_b2 transnext_micro p2t_base --check-only --wait --suite runs/preflight_seed10
~~~

再在选中的空闲 GPU 后台串行训练这四组，每组训练后自动生成预测并评分。

~~~bash
nohup .venv/bin/python -u launch.py --models smt_tiny pvtv2_b2 transnext_micro p2t_base --wait --suite runs/suite_seed10 > queue_seed10.log 2>&1 &
echo $!
tail -f queue_seed10.log
~~~

当前任务日志在 runs/suite_seed10/骨干名/train.log。启动记录包含实际物理 GPU 编号及 UUID。默认按0–7顺序选择，每个任务可以使用不同的空闲卡。没有符合条件的卡时，--wait 每30秒重查。若去掉 --wait，检查发现所有候选卡均忙时便退出。可用 --gpus 7 1 指定允许的卡及优先顺序。利用率暂时为0但有计算进程的卡仍被视为占用。子进程再次检查已绑定UUID，检测到占用时退出。

取得 PKINet-S 权重后，使用同一目录和训练设置补跑第五组。

~~~bash
mkdir -p assets/weights
# 上传作者 ImageNet 权重到 assets/weights/pkinet_s.pth 后继续
.venv/bin/python verify.py --models pkinet_s
.venv/bin/python launch.py --models pkinet_s --check-only --wait --suite runs/preflight_seed10
nohup .venv/bin/python -u launch.py --models pkinet_s --wait --suite runs/suite_seed10 > queue_pkinet.log 2>&1 &
~~~

五组权重都已准备时，完整队列只需省略 --models。默认顺序是 SMT、PVTv2、PKINet、TransNeXt、P2T。

~~~bash
bash bootstrap.sh
.venv/bin/python launch.py --check-only --wait --suite runs/preflight_seed10
nohup .venv/bin/python -u launch.py --wait --suite runs/suite_seed10 > queue_all.log 2>&1 &
~~~

训练意外退出后，仍使用原 suite 加 --resume。它跳过已经完成并校验过的组，从 last.pth 的下一轮恢复中断组。恢复会核对代码、数据、环境和预训练权重。

~~~bash
nohup .venv/bin/python -u launch.py --models smt_tiny pvtv2_b2 transnext_micro p2t_base --resume --wait --suite runs/suite_seed10 > queue_resume.log 2>&1 &
~~~

## 输出与核验

- resolved.json 记录数据、模型、代码和软件指纹，check字段记录真实 batch 4 的零更新损失及梯度检查。
- last.pth 包括网络、Adam、scheduler、GradScaler、Python/NumPy/PyTorch/CUDA和DataLoader随机状态，每轮原子保存。损坏的中间 .part 文件不参与恢复。
- 80-ckpt.pth 和 predictions/ 是固定第80轮的模型和600张原尺寸掩膜。原始logit恢复到原尺寸后sigmoid，以uint8截断保存，无TTA或min-max归一化。
- metrics.json 包括S、wF、Fmax/Favg/F-adaptive、Emax/Eavg/E-adaptive和MAE。test600.csv 用阈值128/255列出逐图TP/FP/FN，包含空前景、小/中/大整图前景占比分组。
- 本启动器以共享文件锁保证单个活动队列。为与之前已部署版本同步，锁路径保留为 /tmp/sbanet-five-gpu6.lock。锁由操作系统自动释放，文件存在本身不表示仍占用锁。
- 服务器的CUDA、真实数据和80轮训练须通过以上命令检验。本地集成记录使用Windows CPU / PyTorch 2.8.0，详见 validation。训练服务器按原配方固定为PyTorch 2.1.2+cu118。

## 源码来源

原 SBA 的载入、解码和损失来自 sanwiches/SBA-Net 的 d35a53bc91e5111f4bb834b1e01c09a1feee74d9，出处及改动记录在 reference_sources.json。设备移动改为跟随输入设备，配置导入延迟设备查询。训练使用 AST 提取的原损失区块，避免复制公式时产生差异。PKINet 使用 mmcv-lite 与 mmengine 的卷积基础层，TransNeXt 使用作者的原生 PyTorch 注意力。

源码下载固定到 prepare.py 中的作者提交，并验证 SHA256。上游代码保留各自原作者许可，下载前可查阅以下仓库。

- https://github.com/AFeng-x/SMT
- https://github.com/whai362/PVT
- https://github.com/PKINet/PKINet
- https://github.com/DaiShiResearch/TransNeXt
- https://github.com/yuhuan-wu/P2T


## 更新 GPU 选择

旧等待队列先按 Ctrl+C 退出，再同步 gpu.py 与 launch.py 后重启。GPU 选择的22项模拟回归检查见 check_gpu_policy.py，覆盖其他卡空闲、0利用率但有进程、启动竞争和已绑定UUID复查。外部程序同时启动造成的竞争仍由启动前复查尽量缩小。


## GPU 7 共享模式与显存检查

用户已明确授权共享GPU 7。--share-gpu7 仅选择物理GPU 7，允许已有计算进程驻留，启动时要求至少20480 MiB可用显存且利用率不超过5%。两次快照和子进程复查均须通过，绑定精确UUID。默认模式仍要求无其他计算进程的空闲卡。

共享模式保留19 GiB PyTorch分配器上限，关闭cuDNN benchmark。CUDA上下文和库另有开销。原版P2T-B虽然通过一次前后向，但包含Adam状态大小缓冲区的检查仍然OOM，不能据此前后向检查直接启动80轮训练。

现在所有共享模式骨干统一对RFB0、RFB1、BEM和最终高分辨率显著图细化路径使用激活重计算。batch=4、352x352、FP32、损失和优化器设置保留。重计算用时间换显存，不增加学习参数，state_dict参数名兼容。采用use_reentrant=False、preserve_rng_state=True，并在重计算时使用BatchNorm统计量的私有副本，避免真实运行统计重复更新。评估和no_grad不进行重计算。实现依据 https://docs.pytorch.org/docs/2.1/checkpoint.html 。

本地CPU比较使用真实解码器和合成五阶段骨干，在batch2、64x64、FP32下，对照更新前解码器验证训练/评估输出、梯度、BatchNorm运行统计以及随机数状态。结果见validation/activation_checkpoint_cpu.json。CPU保存张量字节数只用于验证重计算机制，不能当作服务器CUDA峰值或涨点证据。服务器PyTorch 2.1.2兼容性与真实batch4显存检查仍需执行。

先验证CPU兼容性和GPU策略。

~~~bash
.venv/bin/python check_activation_checkpoint.py && .venv/bin/python check_gpu_policy.py
~~~

再单独检查P2T-B，成功后用同一策略重查其他三组。

~~~bash
.venv/bin/python -u launch.py --models p2t_base --share-gpu7 --check-only --wait --suite runs/preflight_shared_gpu7_checkpoint_seed10
.venv/bin/python -u launch.py --models smt_tiny pvtv2_b2 transnext_micro --share-gpu7 --check-only --wait --suite runs/preflight_shared_gpu7_checkpoint_seed10
~~~

零更新检查先前后向定位活动参数，然后保留两份Adam状态大小缓冲区进行第二次前后向，再分配一份参数大小更新工作区。报告峰值包含这些缓冲区，但仍不执行optimizer.step。检查后恢复初始模型和随机状态。CPU上的初始状态副本减少GPU占用。实际Adam内核和后续数据批次的峰值仍以训练运行记录为准。

新报告应包含activation_checkpointing=true、cudnn_benchmark=false、memory_probe_includes_adam_sized_buffers=true。分配器上限仍为19456 MiB，达到上限时报错并停止当前队列。22项策略回归检查覆盖显式共享、只允许GPU7、显存/利用率门槛、二次快照、UUID绑定及分配器预算。

四组使用新策略检查通过后再启动正式队列。

~~~bash
nohup .venv/bin/python -u launch.py --models smt_tiny pvtv2_b2 transnext_micro p2t_base --share-gpu7 --wait --suite runs/suite_shared_gpu7_checkpoint_seed10 > queue_shared_gpu7_checkpoint.log 2>&1 &
~~~

续训时用相同suite加--resume。共享策略、重计算策略、显存上限和代码版本均参与核对。PKINet-S官方预训练权重仍待补齐。
