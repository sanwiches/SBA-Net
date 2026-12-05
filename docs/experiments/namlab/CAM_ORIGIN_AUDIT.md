# 原 CAM 全背景问题的只读溯源

日期：2026-12-05。六图审阅发现五张有前景涂鸦的样本，其置信图与边界仍全部为 0。已回收诊断，完整结果见 [回收报告](cam_trace_20261205/REPORT.md)，下文保留诊断协议。当前进入 [四组候选预览](CANDIDATE_DESIGN.md)，保留冻结基线和历史指标，尚未开始训练。

工具：tools/namlab/trace_cam_origin.py。输入 --review-run 指向已有的 namlab_input_check_20261204T123419Z_317fd140。

1. 固定原源码与原输入锁；训练清单、涂鸦和边界按已有逐文件 SHA256 核验。
2. 全量扫描 1400 张 PNG，统计全背景/零边界、涂鸦冲突、无标注图片和当前 1400×17 类别标签；不加载全部 CAM 或 MAT。
3. 六个 CAM 字节必须匹配已收到 per_image.json 的哈希，才读取其中自生成的 NPY 对象。该原格式含 CPU Torch 张量，所以使用原 sbanet_repro 环境，并在进程中隐藏全部 GPU；不导入模型、配置或训练器。
4. 比较 keys 与当前 train.txt 对应的类别标签行、is_background、high_res 形状/范围/阈值覆盖；类别行形状或数量一致本身不证明历史顺序。
5. 仅从冻结 imutils.py 中编译 crf_inference_label 函数，不执行模块顶层导入。沿用原阈值 .30/.07、CRF 参数和标签合成逻辑，在 CPU 内存中复演并与旧 PNG 逐像素比较；不写回标签，不任意重标定 CAM。
6. 读取哈希固定的旧 train.log 中路径相关行，核对原 Git/源码状态未变。路径行为空仍保留“实际训练绑定未证明”的状态。

输出在本轮项目 results/cam_origin_UTC时间_随机码 中，保留 png_bank_audit.json、png_bank_summary.json、sample_cam_trace.json、training_path_evidence.json、summary.json 和 status.json。失败保留已完成扫描与 partial_sample_trace.json，不删除或覆盖旧 run。

返回 summary.json、sample_cam_trace.json、training_path_evidence.json；如果失败，返回 status.json 与最后报错。命令完成只代表诊断完成，不自动授予语义质量验收通过，也不触发训练。

本地验证覆盖全背景与前景涂鸦冲突、255 不确定/无标注语义、原始阈值 ties、置信图组合、CAM 形状与有限值，以及仅执行冻结 CRF 函数而不导入原模块。真实 Torch CAM 解包与 pydensecrf 数值复演须由服务器验证，不能把本地替身测试称为真实 CRF 结果。
