# NAMLab 六张训练图输入检查回报

日期：2026-12-04（Asia/Shanghai）。来源为用户粘贴的服务器终端，不是本会话直接运行。

## 已确认通过

运行代码提交：`fa8d93e36f1eef02ffd83ccf2225c21c5c10e40e`。

运行目录：`/home/data2/XintongHu/SBA-Net-NAMLab-CAM/results/namlab_input_check_20261204T123419Z_317fd140`。

- state=completed，NAMLAB_INPUT_SAMPLE_CHECK: PASS。
- 全部 1400 个训练 ID 与 image/scribble/gray/boundary/MAT/CAM/cam_vis 目录的 ID 集合一致。
- 样本为 1337、0032、0978、0225、0534、0467；每张日志均显示 60 个 cell 检查完成，所有相邻层嵌套检查通过。
- 训练清单 SHA256 为 c99db38c992fd62bdcc465dc6150d06917fbb06adb62cfce9d060d1789382518，mean/std SHA256 为 40541d369a8730f477e9b5e62b3e0fbe5484e474e683bb03047d868397dee435，与候选锁一致。
- 原始 Git/源码状态未变；training_started、labels_written、cam_values_modified 均为 false。
- 耗时 20.92497430401272 秒。成功执行证明该次环境具备真实读取 MAT、解码图像及输出可视化所需能力；具体版本仍以 resolved_inputs.json 为准。

## 尚未完成的验收

只有 6 张原生内容已检查，另 1394 张尚未检查，不能写成全量 MAT 通过。NPY CAM 仅作文件身份检查，未反序列化数值。

本会话尚未收到 visuals/ 下的图片、visuals/index.json 和 per_image.json，不能声称视觉审阅通过，不能断言种子冲突、区域跨目标合并或 CAM 扩张情况，也没有确定融合层级/公式。随机样本不保证覆盖背景、无涂鸦、细长结构等专项场景。

## 下一步

保持现有 run 原样，使用标准库 export_input_review.py 校验图片 SHA256 后导出小型 ZIP。包内仅包含此 run 的元数据、逐图统计和已索引 PNG，不包含数据集、权重、批量 CAM 或 MAT。收到包后核对清单并审阅六张图及逐层统计，再决定下一步接入方式。

原始终端证据：[20261204-sample-terminal.txt](20261204-sample-terminal.txt)，6176 字节，SHA256 `03591469195d4bb842be7066c3f2b4a92c91ccdc10b494a74d3b6545098523c9`。提取摘要见 [20261204-sample-summary.json](20261204-sample-summary.json)，此处排版后的 JSON 不是原服务器文件的字节副本。
