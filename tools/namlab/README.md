# NAMLab 实验准备工具

这些工具只需要 Python 3.8+ 与 Git，不导入训练代码、PyTorch 或配置模块。

`audit_server.py` 默认只读、无网络、输出 JSON，不创建报告文件、不调用训练。

```bash
python3 -B tools/namlab/audit_server.py /home/data2/XintongHu/SBA-Net
```

额外核对大权重 SHA256 时加 `--hash-artifacts`。大文件默认只报告存在性、大小及历史哈希，不把历史值冒充本次计算值。软链接、实际 Git 根、各分支/远程、源码 SHA256、与冻结版本的字节比较、硬编码路径存在性和已有同级目录均进入报告。报告不证明迁移完成，须逐项检查数据、环境和实际运行入口。

`create_sibling.py` 默认只预演：

```bash
python3 -B tools/namlab/create_sibling.py \
  --base /home/data2/XintongHu/SBA-Net \
  --destination /home/data2/XintongHu/SBA-Net-NAMLab-CAM \
  --expected-base-head <服务器审计所得完整HEAD>
```

只有现场核查完成后，追加 `--experiment-commit <GitHub已核实的完整实验提交> --apply`。目标必须是不存在的同级目录；路径存在、软链接、嵌套仓库或基线 HEAD 变化均停止。新 clone 来自个人 GitHub 的实验分支，不复制基线未提交文件、不修改基线分支/暂存区，不建立数据链接。最终核对实验提交、基线祖先关系与核心源码一致性，以及基线状态未变。

失败时保留新目录供检查，不自动删除重试。网络传输/clone 错误可能留下部分目录；不能把该目录视为建立完成。正在有其他进程写入基线时，前后状态检查可能检测到并发改动；不自动回滚他人文件。

本地安全验证：

```bash
python3 -B -m unittest discover -s tests -p test_namlab_preflight.py -v
```

命令中尖括号内容须替换为真实输出，不直接照抄执行。服务器首轮最少检查命令见 `docs/experiments/namlab/PLAN.md`。

## 2026-12-04 用户现场回报后的补充

原工作树停留在作者 HEAD，九个修复文件尚未提交；归档分支 ef0a107 已独立存在，保留该状态。审计已增加全部九个修复文件和主模型的字节核对；活动目录缺少归档产物清单时，通过 git show 只读取得固定提交中的清单。清单来自历史 Git 对象，实际产物仍重新检查，不把历史哈希冒充现场哈希。

服务器新 clone 使用用户回报中已配置的个人远程 `git@github-sbanet:sanwiches/SBA-Net.git`，但须在服务器实际执行才能确认成功。完整回报见 `docs/experiments/namlab/server_checks/20261204-review.md`。

`server_create_and_audit.sh` 接收一个已发布的完整实验提交 SHA，在实验室 Linux 服务器执行。它使用已报告的 personal SSH 别名，先检查原路径、原 HEAD、归档分支、父目录和目标不存在，再 clone；随后检查实验版本、核心源码、原 HEAD/工作树状态，最后把只读审计报告写入新项目被忽略的 results/。失败时保留现场，不删除重试；不启动 GPU 训练。不要在当前 Windows 电脑执行建立步骤。

## 输入与层级检查

服务器独立目录已建立，下一步参见 docs/experiments/namlab/INPUT_CHECK.md。check_pseudolabel_inputs.py 默认读取固定 6 张训练图，检查全部 ID 集合和样本的完整层级嵌套，生成原标签对照图；不改 CAM，不生成扩展标签，不训练。路径候选从固定同级项目输入锁获得，并在使用前重新核验。
