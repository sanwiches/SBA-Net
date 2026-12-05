# D1 配对训练启动方式（2026-12-05）

已收到服务器归档成功状态：157份原跟踪文件逐字节核验，工作区干净，当前提交8afec8f640f2c258b2f074d34bae4107b5deeb2b，两组真实batch4验收保留，training_started=false。

将 tools/d1/launch_paired_training.py 原样另存为 /home/data2/XintongHu/start_D1_paired_training_20261205.py。脚本放在项目目录之外，以保持训练工作区干净。

默认无参数或 --plan 只显示方案；下面 --start 是明确启动 **B1随后R1，每组80轮** 的长训练：

```bash
cd /home/data2/XintongHu
/usr/bin/python3 -B start_D1_paired_training_20261205.py --start
```

查看进度：

```bash
/usr/bin/python3 -B /home/data2/XintongHu/start_D1_paired_training_20261205.py --status
```

不需要nohup；后台worker脱离终端会话，所有日志保存在全新runs/d1/paired_train_*目录。可选 --gpu GPU-完整UUID 指定一张获准使用的卡；默认每组开始前三次采样选择空闲RTX3090，排除物理2和历史禁用UUID，要求22GiB空闲、利用率0且无计算进程。它不提供整台共享服务器的显卡预约。

复用现有独立环境与通过的检查，不安装或升级依赖。两组均重新从同一ImageNet初始化开始，固定seed10、352、batch4、Adam和既定调度；R1只在新B1完成后接收其报告，检查初态、实现、输入、环境及全部80轮数据/增强轨迹一致。

第20至80轮每轮保留checkpoint，提前要求至少45GiB空闲磁盘以覆盖两组及余量。模型和训练入口保持原字节；源码和检查报告有变、工作区不干净、数据/环境不符、显卡不空闲时停止。仅在GPU于模型初始化之前变忙且尚无resolved记录时，有限重选显卡；真正训练失败不重跑或自动恢复，不覆盖部分输出。

--start创建新训练，不是恢复上次失败任务；失败后先查看--status及日志，再决定如何使用保留的结果。脚本不选择测试集最优epoch，不自动运行评价；两组完成后生成pair_complete.json并进入单独的固定第80轮评价阶段。

当前仅准备启动器和本地验证，尚未在服务器执行--start。本地验证使用模拟子进程，不运行真实训练。
