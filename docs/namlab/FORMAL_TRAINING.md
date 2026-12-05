# B1/R1 正式80轮训练

2026-12-05：真实三步配对更新已验收，锁为 `provenance/namlab/accepted_smoke_pair.lock.json`，验收提交 de51932f42846eaa6052b61bfbc0637fb049a02e。正式入口已实现并完成本地检查；尚未在服务器启动80轮，不存在正式SOD指标。

## 固定比较

| 组 | 原始SBA-Net损失 | NAMLab粗/中/细辅助BCE |
| --- | --- | --- |
| B1 | 原涂鸦系数1，edge、0.3 smooth、LSC全部保留 | 0 / 0 / 0 |
| R1 | 完全相同 | 0.10 / 0.15 / 0.25 |

冻结配置：`configs/namlab/train_pair.json`。两组分别在新进程从同一VGG16-BN缓存和seed10初始化；完整初态SHA256必须等于 7a6aef7d54a52dd21e5ae57bc5b973e33531125d1c2f1b9c4535e97a9f0dac33。正式训练不用三步权重、check的BatchNorm buffer或历史第80轮权重。仍为全1400图、352输入、batch4、350步/轮、80轮、每组28000次实际更新；本轮不提供断点续训。

只迁移区域监督；网络、推理输入、KTM和RC不变。原始41份源码/config及已验收的18份接入文件均未修改。实际优化复用已通过服务器torch1.9/CUDA检查的 `namlab.smoke.optimizer_steps`；正式循环每轮调用350步，允许普通第一批无正边界，但要求全轮覆盖正边界。非有限损失/梯度/参数、GradScaler跳过真实更新、重复或漏样本均终止本次run，保留诊断。

## 数据顺序、学习率与权重

正式循环使用独立seed10 Torch生成器、shuffle=True、workers=0、drop_last=True；不使用三步检查为了覆盖正边界而安排的样本顺序。普通第一批必须与已验收零更新检查相同：0996/0486/0871/1574，flip为true/true/false/true，更新前原始总损失应在既有容差内一致。B1/R1每轮全部ID、flip和归一化输入/辅助张量指纹合并为epoch哈希；R1每轮核对B1同轮哈希，最终核对全部80轮。

保留原始ExponentialLR gamma0.9：第20轮训练仍用1e-4，保存后首次step；第21轮用9e-5；第80轮用1e-4*0.9^60；20至80轮共61次scheduler.step。保存数量与学习率触发分开：仅保存20/40/60/80轮，仍在每个epoch>=20末尾step。这是节省存储的差异，不更改训练更新日程。检查点保留原 `net`、优化器名、0基 `epoch` 字段，另存scaler、RNG、scheduler待step状态、代码/配方/初态/协议哈希和更新计数；禁止覆盖现有文件。

固定第80轮为主评价权重，不用测试集选择轮数或权重。两组完成后单独审阅推理/评分路径；本入口不读取dense GT或测试集，也不自动评价。单seed训练或训练损失变化不能证明NAMLab改善SOD。

## 服务器启动

项目 `/home/data2/XintongHu/SBA-Net-NAMLab`，环境解释器 `/home/data2/XintongHu/GeleNet/envs/sbanet_repro/bin/python`。先核对并快进到已推送的正式入口提交，源码分支必须为 `exp/namlab-region-20261204` 且干净。默认运行 `tools/namlab/train_pair.py` 只打印方案，不分配GPU、不建run。加入 `--start --gpu auto --sync-results` 才开始B1完整80轮，然后R1完整80轮。

需至少5GiB空闲磁盘和23000MiB空闲显存，CUDA响应通过隔离子进程探测后，两组固定同一张GPU。auto尊重已有单GPU的CUDA_VISIBLE_DEVICES；不满足容量时停止，不减小batch或重置GPU。启动后保持源码HEAD和文件不变。输出全在新的 `runs/train_pair_UTC时间戳_随机码`，不写原始SBA-Net或GeleNet。

启动命令示例（在确认代码提交后运行一次）：

```bash
project=/home/data2/XintongHu/SBA-Net-NAMLab
experiment_python=/home/data2/XintongHu/GeleNet/envs/sbanet_repro/bin/python
"$experiment_python" -B "$project/tools/namlab/train_pair.py"
launch_log=$(mktemp "$project/runs/train_launch_XXXXXX.log")
nohup "$experiment_python" -u -B "$project/tools/namlab/train_pair.py" --start --gpu auto --sync-results >"$launch_log" 2>&1 < /dev/null &
train_pid=$!
printf 'PID=%s\nLOG=%s\n' "$train_pid" "$launch_log"
sleep 5
tail -n 30 "$launch_log"
```

回传PID和启动日志，看到 `B1 FORMAL_TRAINING_STARTED: YES` 和步数后才能确认训练已开始。启动时输入哈希核验可能需要等待。程序打印 `FORMAL_PAIR_COMPLETED` 才表示两组各80轮全部完成；完整结果回传打印的 `train_pair_review.zip`。失败会打印 `train_pair_failure.zip`，保留历史输出；不要把再次启动当作续训。

## 结果同步与记录

`--sync-results` 在同一独立仓库的新worktree `runs/<pair>/result_git` 内创建 `results/namlab_<pair>` 分支。启动计划、两组各20/40/60/80轮、组完成、配对完成或失败都会提交摘要并push personal，然后ls-remote核对远端SHA。训练源码HEAD/index不改变；结果分支推进属于允许的独立变更。远端使用现有personal设置，不重写基线或强推。

提交allowlist仅含protocol、GPU选择、组config/status、每轮汇总、checkpoint哈希索引、summary和Git状态；原始数据、缓存、权重、预测、全部逐步日志不进入Git。`records/namlab/<pair>/...` 内的协议记录源提交与文件哈希，config链接配方/初态，checkpoint索引链接权重/轮次/更新数；形成commit-to-run映射。原有历史runs.csv保持保留，正式结果以独立分支内上述运行记录为准。

完整steps.jsonl留在ignored runs供详细追溯；审阅ZIP只打包小型摘要和同步状态。没有SOD指标时不填假指标，完成后再保存正式指标、可视化索引和评估来源。

推送认证或网络失败会记录 `RESULT_GIT_PENDING`、本地结果提交及精确重试命令，训练继续；不会把未推送报告成已同步。可使用日志里的完整路径：

```bash
/home/data2/XintongHu/GeleNet/envs/sbanet_repro/bin/python -B /home/data2/XintongHu/SBA-Net-NAMLab/tools/namlab/train_pair.py --publish-only /home/data2/XintongHu/SBA-Net-NAMLab/runs/train_pair_实际运行名
```

只在当前组里程碑完成或训练结束后手动重试，以避免和自动发布并行。成功信息为 `RESULT_GIT_VERIFIED`；状态在git_sync.json和git_sync_history.jsonl。同步失败若由于凭据缺失，需用户先修复personal的SSH认证，再执行日志中的重试命令。

## 本地验证范围

本机torch2.8 CPU：完整49项检查48通过、1项因缺OpenCV跳过。新增9项验证原学习率的61次变化及四次保存顺序、已验收更新函数与scheduler封装衔接、1400图流覆盖约束、晚轮配对错位/LR/哈希/非有限结果拒绝、检查点不覆盖，以及真实临时bare Git远端的结果提交/推送/失败重试与源码不变。Python3.8语法检查通过；默认plan-only入口通过。验证摘要在 `records/namlab/formal_train_local_validation.json`。

这些检查验证入口及控制协议；正式80轮运行、长期GPU稳定性、检查点质量与最终SOD指标仍需服务器结果确认。
