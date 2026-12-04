# D1 审计与最小改动方案（2026-12-05）

## 工作区与 Git 检查

当前工作区 SBANet 是交付资料目录，本身不是 Git 仓库。找到同级 SBA-Net-NAMLab 的完整干净源码库：
HEAD=67c0ccf1af191c4d7f3a1e0a3759dbb602e5b5ba，分支 exp/namlab-region-20261204；personal 为 sanwiches/SBA-Net，upstream 为 ZhouHuang23/SBA-Net。
在工作区内新建 D1_MiTB1_NAMLab_20261205 独立 clone，不使用硬链接，不写同级原仓库，保留上游历史。
新分支 exp/mitb1-namlab-region-20261205；GitHub 已连接账户核验为 sanwiches。
服务器 Git 状态目前来自用户已有审计资料，不是本次直接连接的实时核验。

## MiT 结构定位

用户确认“A2mitb1”为现有 MiT-B1＋SpatialPath 实验，保留骨干，新增区域损失。
现有训练入口 main_mit_b1.py / tools/mit_training_runtime.py 明确导入 SSBANet_MiT_B1(pretrained_path=...)。
已有评价脚本将实际模型源列为 model/backbone/MiT_B1.py、SBAFeatureAdapter.py、SpatialPath.py 及 model/networks/SSBANet_MiT_B1.py。
现有梯度验收包含 backbone.spatial、四个 project_stage、fuse、四层 mit.block、BEM、DA0/DA1、边界与显著头。
这些信息来自已交付脚本/检查记录；完整四份模型源码未出现在本地资料或个人 GitHub 现有四分支中，尚不能宣称本次审阅了其内部每层。
服务器位置为 /home/data2/XintongHu/SBA-Net_backbone_exp；源码采集入口将读取用户这份真实实现，不另造 MiT 版本。

## 原训练与数据

原 Trainer 的损失段按 SHA256 锁定后用 AST 原语句复用；不调用具有目录清理副作用的原构造器，不手写近似原损失。
MiT 原 Trainer 标准化 LF 后 SHA256=61ceb352e089d20a47786686b4eb63f172b6a1a8707b927749b74e0ca808d5e1。
fetch4 返回 image/mask/gt/edge/gray，其中 gt 是涂鸦派生弱标签，不是 dense GT。保留真实 Normalize/Resize/ToTensor 和一次 NumPy 水平翻转。
全部1400个训练 ID、mean/std、边界库及每文件哈希由 provenance/namlab/server_inputs_20261204.lock.json 冻结。
已有 MiT 80轮 checkpoint/test600 评价作为历史参考单独复制到 records/d1；不作为本次 R1 的初始化，也不作为新入口配对 B1 的替代。

## NAMLab 区域与监督审计

复用 namlab/region_targets.py / data.py / losses.py，源来自 sanwiches/GeleNet 的 V2-region-supervision@fbc73db47ed21bb2fde32b1bbfe15e63e16dc859。
区域分区已预生成；本次复用原生尺寸传播后 nearest 缩放的缓存，不重新运行未知生成器。
纯 FG 或纯 BG 种子区域扩展，FG/BG 混合和无种子区域忽略；原像素排除。按实际层数L取四分位三个槽，重复槽如实保留。
缓存与原图/涂鸦/gray/边界逐文件核验；复现原 loader 同一次翻转及随机状态；不消耗额外全局随机数。
已收到旧 VGG NAMLab batch4 检查包：原损失/输出梯度一致、优化器更新0、可学习参数不变。
该包使用 torch1.9.0+cu111，而 MiT 已验证为2.1.2+cu118，故 D1 使用独立 MiT 依赖副本并重新验收，不能把旧检查当作 D1 GPU 已通过。

## 最小改动

1. 保留 core/config/model/namlab 字节不变；增加独立 d1 包与配对 JSON 配置。
2. 只采集真实 MiT 模型源至 vendor/mit_source，并验证导入路径、构造器和源文件 SHA256。
3. 复用区域数据适配和原损失 AST；同一次 forward 后添加三项辅助 BCE，一次总反向。
4. 用独立训练循环避开原目录删除；保留 Adam、保存时间点和调度位置。
5. 先零更新真实 batch4，再获准做新 run 训练；测试仅用第80轮与冻结九指标协议。

## 当前尚未验证

没有服务器连接配置，无法直接读取 MiT 完整源码、创建服务器 GPU 环境、现场核对数据缓存或运行真实 batch4。
本地标准库/CPU夹具通过只证明接入机制和协议；不证明真实网络显存、原 Canny/LSC CUDA 或最终指标。

## 收尾工作区检查

同级 NAMLab 仓库由开始时干净变为存在 check_runtime.py 修改及 smoke_pair 等新增文件；这是本任务期间观察到的外部变更。本任务只读该仓库，未覆盖或混入这些修改。D1 保持初始67c0ccf快照，core/config/model/namlab相对该提交无内容差异；详细状态见 records/d1/workspace_audit.json。
