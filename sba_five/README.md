# SBA-Net 五骨干替换实验

本目录接入 SMT-Tiny、PVTv2-B2、PKINet-S、TransNeXt-Micro（TransNeXt-M）和 P2T-Base（P2T-B）。默认单卡串行执行。按照 2026-12-13 用户 GPU 快照，唯一允许的卡是物理 GPU 6，PCI 为 00000000:3F:00.0。启动器在每个任务前复查两次计算进程、显存与利用率，再以 UUID 设置 CUDA_VISIBLE_DEVICES，模型看到的逻辑设备为 cuda:0。

## 实验配方

| 项目 | 设置 |
|---|---|
| 训练 / 测试 | S-EOR 1400 / EORSSD 600，检查 ID、文件指纹和划分不重叠 |
| 输入、batch、种子 | 352×352、4、10 |
| 训练 | Adam，lr=1e-4，weight_decay=5e-4，80 轮 |
| 学习率 | 沿用原代码，从第20轮结束开始每轮乘0.9 |
| 数值 | FP32 前向与原训练损失，GradScaler，无 autocast |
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

再在 GPU 6 后台串行训练这四组，每组训练后自动生成预测并评分。

~~~bash
nohup .venv/bin/python -u launch.py --models smt_tiny pvtv2_b2 transnext_micro p2t_base --wait --suite runs/suite_seed10 > queue_seed10.log 2>&1 &
echo $!
tail -f queue_seed10.log
~~~

当前任务日志在 runs/suite_seed10/骨干名/train.log。日志名含物理 GPU 6 对应的 UUID。GPU 6 被其他计算任务占用时，--wait 每30秒重查。若去掉 --wait，启动检查发现占用便退出。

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
- 每个suite仅一个活动队列。/tmp/sbanet-five-gpu6.lock 由操作系统自动释放，文件存在本身不表示仍占用锁。
- 服务器的CUDA、真实数据和80轮训练须通过以上命令检验。本地集成记录使用Windows CPU / PyTorch 2.8.0，详见 validation。训练服务器按原配方固定为PyTorch 2.1.2+cu118。

## 源码来源

原 SBA 的载入、解码和损失来自 sanwiches/SBA-Net 的 d35a53bc91e5111f4bb834b1e01c09a1feee74d9，出处及改动记录在 reference_sources.json。设备移动改为跟随输入设备，配置导入延迟设备查询。训练使用 AST 提取的原损失区块，避免复制公式时产生差异。PKINet 使用 mmcv-lite 与 mmengine 的卷积基础层，TransNeXt 使用作者的原生 PyTorch 注意力。

源码下载固定到 prepare.py 中的作者提交，并验证 SHA256。上游代码保留各自原作者许可，下载前可查阅以下仓库。

- https://github.com/AFeng-x/SMT
- https://github.com/whai362/PVT
- https://github.com/PKINet/PKINet
- https://github.com/DaiShiResearch/TransNeXt
- https://github.com/yuhuan-wu/P2T
