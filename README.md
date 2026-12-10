# D2 固定末轮评价与可视化归档

本分支以 D2 训练源码 `22b97446c7592069e0f0350ab28c3adf36c2b512` 为父提交，增加评价工具，不修改模型、训练器或损失。

- [已完成的训练评价与曲线](archive/README.md)：读取已归档的真实80轮训练记录。
- `tools/evaluate_d2.py`：服务器后台推理、PySODMetrics 1.6.2评价、逐图诊断、S1/VGG配对复算、可视化与独立结果分支推送。
- `tests/test_d2_evaluation.py`：空GT、保存灰度尺度、RGB GT、尺寸/选项歧义、训练状态和归档可重试性的合成测试。

当前没有 D2 正式测试指标或预测图。云端工作区没有实验室服务器权重、测试集或 PyTorch；仅完成训练记录审计、图表生成、13项合成测试和语法检查。实际600图评价须在服务器运行。

## 服务器一次启动

在已经训练完成的实验室服务器终端复制下列整段。使用现有 `personal` 远端认证，建立独立评价目录；后台运行，退出SSH后继续。

```bash
D2_PROJECT=/home/data2/XintongHu/SBA-Net-Swin-S2-NAMLab
D2_EVAL=/home/data2/XintongHu/SBA-Net-D2-Evaluation-20261210
git clone --single-branch --branch analysis/swin-s2-evaluation-20261210 \
  "$(git -C "$D2_PROJECT" remote get-url personal)" "$D2_EVAL" &&
git -C "$D2_EVAL" remote set-url --push origin \
  "$(git -C "$D2_PROJECT" remote get-url --push personal)" &&
/usr/bin/python3 -B "$D2_EVAL/tools/evaluate_d2.py" start \
  --project "$D2_PROJECT" \
  --eval-python /home/data2/XintongHu/GeleNet/envs/sod_eval_162/bin/python \
  --gpu 5 --push
```

2026-12-10用户已同意将本次评价从GPU4改至GPU5，上述命令显式传入 `--gpu 5`。脚本支持显式选择物理GPU4/5，默认仍为4；所选GPU需无计算进程、利用率不高于5%、至少8GB空余，CUDA初始化前再次核查。繁忙时停止，不自动切换显卡。仅显式传入 `--gpu cpu` 时使用CPU。GPU1/3不用于评价，不停止已有任务，不改变训练环境。

自动发现历史预测：S1目录及指定VGG原运行目录中，ID严格匹配这600张的唯一预测目录。多份时停止并在status中说明，需要在新启动时用 `--s1-preds` / `--vgg-preds` 指定；缺失时报告该对照未完成。测试图像、GT和预测存在任何尺寸不一致都停止，不静默缩放。环境路径来自已归档的迁移记录。

清单路径兼容数据集根目录及 train/test 子目录、ImageSets、ImageSets/Main、splits；也可显式传入 `--test-list` / `--train-list`。找到的清单必须与对应图像ID集合完全一致，且无重复。训练清单必须匹配D2训练时记录的SHA256。若没有 test 清单，则按现有 test/image 与 test/gt 的600对清点评价，并明确标记官方测试清单身份未验证；不创建数据集文件。训练图像仍须1400张、与测试集无交集。

## 查看进度和失败重试

```bash
/usr/bin/python3 -B /home/data2/XintongHu/SBA-Net-D2-Evaluation-20261210/tools/evaluate_d2.py status
```

状态按 preflight → infer → metrics → plot → archive → complete 推进。失败查看输出目录的 `controller.log` 或对应阶段日志；部分结果保留。不要反复运行首次clone命令。

推送失败而评价已完成时，仅重试归档，不重新推理：

```bash
/usr/bin/python3 -B /home/data2/XintongHu/SBA-Net-D2-Evaluation-20261210/tools/evaluate_d2.py sync
```

只创建新的 `results/d2-evaluation-test600_...` 分支，不切换或重写任何训练分支。通过临时Git索引和commit-tree归档；推送后核对远端SHA。新结果目录README为入口，附正式九指标、原尺度CSV、配对差值、测试清单/输入哈希、展示图和逐案例六联图；完整600张预测、checkpoint和数据不作为Git文件上传。

视觉观察状态保留为 `pending_human_visual_review`。自动候选不等于已确认细长结构修复，正式指标与原尺度诊断不混用。结果出来后读取 `metrics.json`、`diagnostics.json`、`comparison.json` 和展示图，再评价NAMLab的收益与代价。

PySODMetrics API核对来源：[官方 v1.6.2](https://github.com/lartpang/PySODMetrics/tree/v1.6.2/py_sod_metrics)；可视化辅助函数沿用本仓库 [S1归档中的工具](https://github.com/sanwiches/SBA-Net/blob/9ef722855df0535b0b560435ea451cda4c38f7c2/tools/diagnostics/visualize_baseline.py)。
