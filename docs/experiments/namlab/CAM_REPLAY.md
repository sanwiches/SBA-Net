# 固定分类权重的 CPU 归一化配对复演

日期：2026-12-05（Asia/Shanghai）。状态：入口及本地 10 项规则/真实源码检查通过；真实 Torch 构造、严格权重加载和前向尚待服务器执行。本机没有 Torch。

## 要回答的问题

1. 当前可读、哈希固定的分类权重，配合冻结 CAM 源码和 current_normfix，能否在记录的容差内复演保存的六图 low/high CAM？
2. 保持权重、数据、类别与所有推理步骤一致，仅使用旧 Git Normalize 定义，目标响应和 ReLU 前输出怎样变化？
3. 两种配方下是否均在分类器输出阶段没有正响应，还是输入配方对结果有明显影响？

历史归一化仅为有源码依据的敏感性探针；不是认定其正确，更不能依据 600 张测试 GT 选配方。即使某配方视觉更合理，也不自动证明历史训练使用了它。

## 固定与唯一变化

配置 config/namlab/cam_replay.json 固定 checkpoint 路径、94583768 字节与 SHA256 e62fdd0f903c0f189a902bf89e13c9216256364969da4766d5b495896e569b94；只接受该完整 state_dict，禁止部分加载、替换类别头或重写键名。

同六个训练 ID、原 JPEG/涂鸦/保存 confidence/CAM 字节哈希、train.txt、mean/std、17 类标签行保持一致。RGB 使用与冻结流程相同的 imageio 解码；两配方经原 Normalize 定义后按原推理入口转 float32，堆叠原图和水平翻转。使用 eval、no_grad、原生尺寸、单尺度、同一 CAM.infer；不运行 CAM.forward 的训练路径。

只从冻结源码 AST 选出骨干定义和 CAM 类，不执行原配置、日志器或模块顶层导入。CAM 构造器仅在内存把 pretrained=True 改为 False，避免下载初始化权重；完整严格加载后逐键验证数值、dtype 和共享别名均与锁定 checkpoint 一致。原始文件不做此修改，架构/步长/分类头不变；验证失败立即停止。

stage4 的只读 hook 记录分类器卷积输出，验证 infer 等于原 ReLU、翻转、相加表达式。复用原 stride4/stride16 上采样、原图裁剪、正类别选择和每通道 max+1e-5 归一化。没有任意放大、平滑、阈值调参或 NAMLab 区域处理。

## 输出与限制

每图/配方记录 low/high 与保存 CAM 的最大/平均误差、精确相等、allclose（atol=rtol=1e-4）及 .30/.07 掩码变化。容差用于 CPU 对旧产物的数值诊断，不能当作逐位复现、训练协议或语义质量验收。零图相等也不表示分割有效。

记录原生坐标峰值、种子处数值、阈值支持、原始/翻转两路的分类器 ReLU 前统计、类别头权重行与首层 BN running 统计；运行后校验全部模型状态及 buffer 未变，源文件/输入/权重 SHA256 未变。0467 沿原 is_background 分支跳过前向，不擅自补类别；0881 不在本轮模型前向名单内，冲突继续保留。

CPU 限制为 2 个线程，GPU 对进程不可见。最多五张前景图×两种配方共十次 infer。会真实加载现有分类 checkpoint 并做诊断前向；不优化任何参数、不训练、不生成正式标签、不导出 CAM 数组、不加载 SBA-Net 主网权重。

入口 tools/namlab/replay_cam_normalization.py 新建 results/cam_replay_UTC_随机码；resolved_replay.json 记录前向前状态，summary/status 记录实际完成状态。产物仅元数据与六张固定 [0,1] 色域展示拼图，自动打包 cam_replay_review.zip。失败保留 status.json 与 partial_per_image.json。

完整迁移、历史权重生成绑定、历史训练配方、0881 类别来源、其余 1394 个 MAT 和生产融合验收不会因该诊断运行成功而自动变为通过。结果出来后再决定是否需要独立的 CAM 控制重跑；既有基线和正式 600 图指标原样保留。
