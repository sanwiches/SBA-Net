# 下一阶段：同设置MiT对照，随后配对重复种子

默认只补跑 MiT-B1 / seed10 / 80轮。既有 TransNeXt-Micro seed10 为锚点。完成并检查新MiT对照后，再执行配对seed20、30，最后决定区域完整性消融。

配置保持352×352、真实batch4、FP32、Adam lr1e-4/weight_decay5e-4、原scheduler与损失、区域权重[0,0,0]。计算设置固定为激活重计算开启、cuDNN benchmark=False、19 GiB分配器预算。GPU选择与计算设置分离，所以在空闲卡上仍可与已审阅运行保持同一计算设置。

每次选择物理0–7号卡中无计算PID、占用≤256 MiB、空余≥22528 MiB且利用率为0的卡，二次快照并按UUID绑定；工作进程在导入Torch前复查，训练前再次复查。没有符合条件的卡就等待。此入口不支持共享卡。

## 运行

把此目录放入原数据根目录下的 `SBA_phase2_confirm_20261216/phase2_confirm`，与已有的 `SBA-five-backbones-20261213` 和 `SBA-Net_backbone_exp` 目录并列。脚本按相对位置自动推导路径，共用已部署项目的`.venv`、数据与参考代码。MiT预训练文件内容必须匹配已审阅SHA256：

`b78b1406dc196a2df23b6b21405503c459bf0a2759853209bddd80792c30afe4`

默认命令包含CPU策略检查、真实MiT文件核验/完整加载、CPU五级输出和梯度检查，然后等待空闲卡。CUDA真实batch4零更新预检通过后，原训练器才进入80轮训练。

```bash
nohup bash run_baseline.sh > baseline_queue.log 2>&1 < /dev/null &
tail -n 30 baseline_queue.log
```

日志和结果保存在 `runs/confirmation_20261216/seed10/mit_b1/`，其中训练日志为`train.log`，完成后自动CPU评分。等待时不分配CUDA显存。

仅做CUDA预检：

```bash
PROJECT="$(cd ../.. && pwd)/SBA-five-backbones-20261213/sba_five"
"$PROJECT/.venv/bin/python" launch.py --stage baseline --check-only --wait
```

MiT seed10完成并分析后，第二批四个配对运行：

```bash
PROJECT="$(cd ../.. && pwd)/SBA-five-backbones-20261213/sba_five"
nohup "$PROJECT/.venv/bin/python" -u launch.py --stage repeats --wait > repeats_queue.log 2>&1 < /dev/null &
```

续训时同一命令加`--resume`。会核对本阶段脚本、共同参考代码、数据与评分库指纹。评分库固定1.6.2并核对两个核心源码摘要。已完成模型可在校验权重摘要后跳过并重新评分。

## 本地验证与范围

- 新阶段9项CPU策略检查通过，原22项GPU选择检查通过。
- MiT五级接口、反向梯度和176张量完整加载的合成往返通过。合成往返不证明真实ImageNet文件已在本地加载。
- 真实历史MiT文件已由用户确认在服务器存在（约53MB），服务器命令会继续核对SHA256和实际加载。
- 截至用户提供的2026-12-16 14:47:05快照，8张卡均有计算进程；尚未通过本助手启动任何新训练。

`mit_b1.py`来自sanwiches/SBA-Net固定提交d35a53bc91e5111f4bb834b1e01c09a1feee74d9，原上游NVlabs SegFormer授权见本目录LICENSE.NVIDIA-SegFormer.txt。共同训练器仍取现有sba_five目录；新工厂复用同一个FeatureAdapter，仅注册MiT编码器。
