# 变更说明

新增 d1/common.py、prepare.py、setup_environment.py、runtime.py、evaluate.py、record_results.py 及入口、配置、测试、审计和运行记录。
继承的 core、config、model、namlab 无实际差异，60份基线/区域来源文件被额外 SHA256 锁定。
复用两份已交付脚本作为环境复制/评价协议参考，只调用其所需函数，不执行原 main 或长训练启动器。
控制组 B1 和区域组 R1 从同一 ImageNet 初始化配对；历史 MiT 结果仅作旁证。

本地创建 .venv-check（Python3.10.4，无 pip/第三方依赖）；标准库检查使用该环境。
张量与原 AST loss 的 CPU 检查使用现成 Python3.11.15/PyTorch2.8.0+cu129/NumPy2.4.3，不安装、不升级其中依赖。
调度测试只运行8x8、单卷积模型的80个合成 CPU 步骤，不是S-EOR/MiT训练；临时权重随临时测试目录清理。

服务器环境复制保留已验证 torch2.1.2+cu118、numpy1.24.1、OpenCV4.12.0 及实际其他包版本，完整副本与每文件哈希留在 ignored 环境。
默认不下载权重，未复制数据或旧 checkpoint，未执行服务器训练或产生 D1 新评价。
