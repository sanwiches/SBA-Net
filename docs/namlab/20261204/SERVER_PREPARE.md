# 第二步：独立服务器目录与离线区域标签

已收到的现场审计见STATE_AUDIT.md顶端。本步骤从个人GitHub的exp/namlab-region-20261204分支克隆至/home/data2/XintongHu/SBA-Net-NAMLab；不使用原脏工作树作为clone源，不在原仓库fetch/切换分支。目录已存在或为符号链接时停止，不覆盖。GitHub仍为个人SBA-Net仓库的新实验分支，非另建远程仓库。

## 执行范围

入口tools/namlab/check_region_inputs.py在已有sbanet_repro环境中用CPU运行。它不导入cfg、模型或训练器，不触发VGG下载，不读取稠密GT，不启动GPU/训练，也不调用NAMLab二进制或重生成CAM/边界。namlab/region_targets.py为锁定GeleNet区域传播规则的独立移植，保留冲突/无种子忽略、原始涂鸦排除和重复层槽规则；新增明确的MAT整数ID/非有限值检查。

每份image/scribble/gray/boundary都先按已上传服务器审计的逐文件SHA256核验，再解码同一份字节。涂鸦使用cv2 IMREAD_COLOR，与fetch4读取行为一致；要求三个通道一致且取值0/1/2，不猜测彩色类别。区域库必须与1400训练ID严格相等，MAT的segs须为1xL/Lx1 cell，所有层的矩阵形状须与原图相同；三个分位层执行整数值检查、传播与统计。所选层区域数必须非递减，异常时停止，不自动反转层序或补层。层数/区域数检查不冒充完整层级嵌套证明。

准备的target/mask均用cv2最近邻到352，并检查与同样变换后的原始valid mask不重叠。保存各层有效像素、前景/背景扩展数、冲突/无种子数、短层级重复及源MAT哈希。6个训练样本在处理前用固定seed10随机抽取，输出RGB/原始涂鸦/粗/中/细叠加图；FG红、BG绿，未知不染色，原始涂鸦在各列重绘并在索引声明。图中无GT。

## 输出与验收

输出仅在新项目runs/preflight_时间戳_随机码，已有目录拒绝复用。--prepare-targets保存1400份targets/*.npz，每份包含3x352x352的targets/masks和实际levels。其他输出包括status.json、config.json、per_image.json、summary.json、visuals/index.json及6张图。所有缓存和图在ignored runs内；回传核验后，将小型摘要/索引/代表图按需归档到records，完整缓存/原始输入不进入Git。

每10张打印进度，完成应显示OFFLINE_REGION_PREPARATION: PASS、images=1400、training_started=false、optimizer_updates=0。首先核对原41份源码/配置未改；读取前后核对原SBA-Net、GeleNet和新clone的Git状态。错误会保留status.json与partial_records.json并退出，不清除失败目录、不自动训练、不在旧结果上续写。

成功后回传summary.json、config.json、visuals/index.json以及6张叠加图。若失败，回传最后终端输出和该run的status.json；即使状态失败，原基线也不应被切换或清理。

## 验证范围与下一步

本地14项检查中13通过，1项因当前解释器无OpenCV而跳过；新Python源码通过3.8语法解析，原41份源码/配置SHA256仍相同。没有本地真实MAT、OpenCV/SciPy或CUDA运行证明；服务器命令将执行真实数据预检。原训练器与损失尚未接入新缓存；通过并审阅本步骤后，继续新增独立adapter/入口，实现一次共同翻转和真实batch4的原损失/辅助损失检查。

原环境解释器候选沿用已有记录/home/data2/XintongHu/GeleNet/envs/sbanet_repro/bin/python。最终聊天中的完整命令检查其存在；缺失时停止并报告，不安装/升级依赖或猜测替代环境。
