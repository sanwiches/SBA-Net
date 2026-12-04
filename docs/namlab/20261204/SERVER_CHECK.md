# 服务器现场检查：下一步操作

在已有Linux服务器终端执行。先下载本分支的tools/namlab/audit_server_state.py到一个全新/tmp文件，再用python3 -B执行；当前聊天提供的是固定commit的完整命令。Python3.8+及Git即可，不需要激活CUDA环境或安装包。

参数：--parent /home/data2/XintongHu --verify-remote --hash-large-artifacts --hash-inputs。

脚本会打印REPORT_DIR，目录包含summary.txt和audit.json。把终端summary及audit.json回传。--hash-inputs会流式读取训练原图/涂鸦/gray和冻结PNG库，--hash-large-artifacts会读取约259MB旧权重；均不复制、不改写原文件。

检查范围包括两个原仓库的HEAD/branch/status/remotes、暂存与未暂存diff哈希、index哈希、同级目录及符号链接目标；能找到固定基线对象时逐文件比较原41份源码/配置；只读探测旧数据/边界/权重候选，有限深度查找NAMLab区域候选目录。不会fetch/checkout/stash/reset/commit/训练，也不把缺失数据或dirty tree当作需要自动修复的错误。

报告输出必须是全新目录，且位于两个原项目之外。未显式指定--out时使用系统临时目录中新建的sbanet_namlab_audit_*。检查前后比对原Git状态，出现变化则报告错误并检查其他并发操作。不存在的仓库/缺失的基线对象如实记为unavailable，不冒充已验证。

本工具是状态采集，不是数据语义验收。没有解码图像/涂鸦/MAT、验证区域层序或进行GPU检查；这些在确定真实数据与分区路径后继续。报告将使下一步能够确定是否已有SBA-Net-NAMLab目录、是否仍在骨干实验分支，以及应当复用哪份冻结输入。原始目录即使有未提交修改也完整保留。
