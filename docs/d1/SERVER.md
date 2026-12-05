# 服务器执行说明

本次尚未连接服务器，以下是已准备入口，不代表这些步骤已经执行。原有数据、模型和环境保持原位置读取。
新仓库路径建议 /home/data2/XintongHu/SBA-Net-MiTB1-NAMLab-D1；如已存在先检查，不覆盖。

## 准备与检查（不启动长训练）

从个人仓库获取 exp/mitb1-namlab-region-20261205 到上述全新目录。切到仓库根目录后：

```bash
/usr/bin/python3 -B -m d1.prepare
/usr/bin/python3 -B -m d1.prepare --apply
/usr/bin/python3 -B -m d1.setup_environment --apply
```

prepare 的 --apply 只采集现有 SBA-Net_backbone_exp/model 下 Python 源码，并写入新项目 vendor/mit_source 与来源锁。
要求旧 trainer 哈希吻合；源目录不写。环境准备只创建新项目 environments/d1_mitb1_py38，使用已验证的独立依赖复制流程。
如源码合同或依赖版本不同，保留现场并停止，不替换模型或升级原环境。

人工/代理检查采集后的模型、适配器和导入依赖；将 vendor/mit_source 与 provenance/d1/mit_sources.lock.json 提交到本分支再同步。
先 review git diff --stat，确认没有原始数据或权重。

在用户指定并授权的空闲GPU上设置 CUDA_VISIBLE_DEVICES 为一个完整 GPU UUID。沿用历史规则排除物理2，空闲至少22GiB、利用率0、无计算进程；此检查不等于全服务器预约。

```bash
./environments/d1_mitb1_py38/bin/python -I -B run_d1.py --config configs/d1/control.json --mode check
./environments/d1_mitb1_py38/bin/python -I -B run_d1.py --config configs/d1/region.json --mode check
```

每次会打印全新的 RESULT_DIRECTORY。通过标准：原损失值和输出梯度一致、区域梯度有效、各 MiT/SpatialPath/显著/边界分支梯度有限且非零、optimizer_updates=0、可学习参数完全不变。
只读验证全部1400缓存及输入、模型源码和独立环境快照。BatchNorm buffers 可在这次临时进程更新；不保存 check 权重。
如果进程异常退出保留 .active.lock，先核对其中PID已退出，再处理该锁，不自动删除其他进程的锁。

## 获准后的正式训练

以下路径为说明占位，必须换成刚通过检查的真实目录。两组均重新从同一 ImageNet 初始化开始。
训练前代码必须已提交、工作区干净。先 B1，完成后再 R1；两组绝不覆盖旧结果。

```bash
./environments/d1_mitb1_py38/bin/python -I -B run_d1.py --config configs/d1/control.json --mode train --check-report /真实B1检查目录/check.json
./environments/d1_mitb1_py38/bin/python -I -B run_d1.py --config configs/d1/region.json --mode train --check-report /真实R1检查目录/check.json --pair-report /真实B1训练目录/train_complete.json
```

R1核对初始完整模型哈希、实现/模型源/输入/预处理/环境快照；完成后逐epoch核对数据及翻转顺序。两组均固定第80轮，不用test600挑epoch或权重。
单seed只作为可行性比较；不以历史MiT结果替代新B1，不声称多seed统计结论。

## 推理和九指标评价

```bash
./environments/d1_mitb1_py38/bin/python -I -B evaluate_d1.py --phase infer --training-run /真实训练目录
/已有sod_eval_162/bin/python -I -B evaluate_d1.py --phase score --evaluation /刚生成的评价目录
/已有sod_eval_162/bin/python -I -B evaluate_d1.py --phase compare --control-evaluation /B1评价目录 --evaluation /R1评价目录
```

sod_eval_162 使用已验证的 Python3.10/PySODMetrics1.6.2/NumPy1.24.4/SciPy1.10.1/Pillow9.5.0/OpenCV4.8.1；如既有环境依赖用户包路径，先核验其来源再按原方式启动，不能为方便随意装包升级。
先复算原历史基线九指标，差异全部<=1e-9才接受新评分。测试输入/GT600张哈希固定，训练/测试ID不交叠。

## 小型结果同步

```bash
/usr/bin/python3 -B -m d1.record_results --run /真实训练目录 --evaluation /对应评价目录
```

将 records/d1 下新生成的小型记录、runs.csv 与必要源码提交并推送本独立分支。
不会复制 checkpoint、数据集、区域NPZ或600张预测；assets.json只记录路径/大小/SHA256。
训练产生的源码commit记录指向训练前提交，后续结果提交不改变其来源。

## 环境和B1已完成、R1因显卡暂忙停止（2026-12-05）

收到终端日志报告：独立环境创建通过、11份真实模型源已采集、7002份输入核验通过、B1真实batch零更新检查通过；R1在GPU空闲门槛处停止，未进入模型计算。原始JSON尚待核查包回传核验。
此时保留现有安装，不重跑安装器。将 tools/d1/retry_region_check.py 另存为 /home/data2/XintongHu/retry_D1_region_check_20261205.py，然后执行：

```bash
cd /home/data2/XintongHu
set -o pipefail
/usr/bin/python3 -B retry_D1_region_check_20261205.py --apply 2>&1 | tee "D1_R1_retry_$(date +%Y%m%d_%H%M%S).log"
```

脚本重新三次采样选择空闲GPU，沿用物理2及既定UUID排除规则、22GiB和无进程门槛，只执行R1零更新check；仅当再次在模型初始化前遇到同一GPU忙错误时有限换卡重试。其他失败保留并停止。不会重建环境、重跑B1、启动训练或改原源码。输出ZIP含B1与新R1记录、模型Python源码和来源锁；完成后回传最后RETURN_REVIEW_ZIP文件。

## 两组真实检查通过后的源码归档

当前回传包两组均通过，见 REAL_BATCH_VERIFIED.md。下载单文件 finalize_D1_preflight_20261205.py 上传到 /home/data2/XintongHu/ 后，用 /usr/bin/python3 -B finalize_D1_preflight_20261205.py --apply 执行离线归档同步。
脚本先逐文件核对原HEAD字节、真实模型和两个check报告，拒绝覆盖真实本地改动及未知文件；只快进本独立D1仓库、修正精确保留字节的Git规则，保留私有环境和历史runs。不会训练。成功输出 D1_SOURCE_ARCHIVE_READY: PASS 和 RETURN_STATUS_JSON。
