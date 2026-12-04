# 运行登记

runs.csv 已登记一次用户终端报告完成的离线辅助标签准备；本项目尚无新训练。配置哈希等空字段表示原始文件尚未收到，不补造。原80轮历史run见provenance/namlab/baseline.lock.json及原docs/reproduction/20261203，不能登记为本次新运行。

每个真实run增加一行，运行前冻结code_commit/config/input/initial_state，运行结束填checkpoint哈希和completed/failed；正式指标与诊断指标分开存放于本目录的run子目录。日志摘要应含所有损失分量、有效像素、学习率、epoch/step和硬件/环境；附pred/GT配对索引与可视化索引。完整产物使用外部/ignored路径并记录路径及哈希。
