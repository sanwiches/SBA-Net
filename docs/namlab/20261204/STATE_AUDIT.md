# SBA-Net / NAMLab 迁移前核查（2026-12-04，北京时间）

## GitHub 基线检查

- 个人仓库：https://github.com/sanwiches/SBA-Net 。已用连接器及 git ls-remote 分别查询。
- 固定基线分支：`repro/s-eor-paper-corrected-baseline-20261203`。
- 固定提交：`ef0a10717683a2781c04c575b3ef1fd894b10829`。
- 作者代码基点：`647c1fbdfb0459cde758c45e8429a10aef0728f1`。它不是本次已修正复现的控制组。
- 诊断分支：`analysis/s-eor-baseline-visualization-20261204`，查询时为 `860e06a6aaf40ff6f39166c1aad2c822b1e33442`。不把诊断分支当作训练基线。
- 查询时未发现 NAMLab 实验分支；本次新建 `exp/namlab-region-20261204`，从固定基线派生。

## 本地目录与工作树检查

当前原目录是 `D:/myfile/learning/大三上/课题组/12.3/SBANet`，为交付/诊断资料目录，无 `.git`；在该目录执行 git rev-parse 确认不属于 Git 仓库，因此没有可报告的本地原仓库 HEAD、remotes 或未提交 diff。

本次建立独立 clone：`D:/myfile/learning/大三上/课题组/12.3/SBA-Net-NAMLab`，拥有独立 `.git`，不是共享原仓库管理目录的 worktree。初始工作树干净，HEAD 精确等于固定基线。原资料目录没有写入。

新 clone 的 personal 为 `https://github.com/sanwiches/SBA-Net.git`；upstream 为 `https://github.com/ZhouHuang23/SBA-Net.git`。只向 personal 的新实验分支推送，不更新原复现分支或诊断分支。沿用个人远程的独立实验分支，不表示另建了 GitHub 仓库。

本地 GeleNet 资料在课题组 `11.19吸收马同学周记入门并理解主要文章中边界应用最后使用namlab/GeleNet`。区域监督工作目录在课题组 `11.26过一遍马同学的论文同时看看namlab加入后是否有效果_对标马同学的结果看看有没有更好_同时引入分层如何结合图片结果分析原因看怎么改模型/GeleNet_NAMLab_阶段性实验总结_20261124_含图表与证据/region_supervision_work`。它们不与本机 SBANet 同级，也不能当作服务器 sibling 布局的证明。后者四个核心 Python 文件的 Git blob 与下述远端固定提交逐一相同。

## GeleNet / NAMLab 检查

正确迁移来源是 [V2-region-supervision 固定提交](https://github.com/sanwiches/GeleNet/tree/fbc73db47ed21bb2fde32b1bbfe15e63e16dc859)，不是 main，也不是 V3 KTM。

已核对 `region_targets.py`、`region_supervision_loss.py`、`region_weight_schedule.py`、准备/加载/训练代码，以及 2026-11-24 固定/渐进结果与可视化记录。每图按可用 L 层取 floor(L/4)、floor(L/2)、floor(3L/4)，各自下限为 1。仅有一种已观察标签的区域才向未知像素传播；冲突/无种子区域忽略，原始涂鸦排除在辅助项之外。

GeleNet 固定方案第44轮：S 0.7930900897201398、MAE 0.022121522743581146；对应1260/140基线 S 0.5236451686998322、MAE 0.1263833870420688。这些是既有单种子服务器报告，非本次重算，且包含原始 BCE 权重从1变0.5的配方变化。渐进未整体超过固定方案；不能把这些结果写成 SBA-Net 提升或纯区域组件的因果效果。

## SBA-Net 论文与代码接口检查

[论文](https://arxiv.org/html/2202.03501) 的 BAM/BLG 边界监督与涂鸦显著性监督分属不同路径。固定复现 `SSBANet.forward` 返回 `boundary_out, sal`，两者供 trainer 使用为 logits。实际 trainer 总损失为边界项 + 原始涂鸦 BCE + 0.3平滑项 + LSC；LSC 为当前代码已有项，不能因为论文式(9)未列它就删除。

`data_loader_fetch4` 返回 image/mask/gt/edge/gray 五项。原始涂鸦编码0未知、1前景、2背景；此处 gt 是由涂鸦解码的目标，不是完整稠密 GT。实际增强是 Normalize→Resize→一次 RandomHorizontalFlip→ToTensor，不能把 YAML 中未被此 loader 执行的增强列表当作实际增强。

## 服务器当前状态检查：待取得现场报告

旧记录指向 `/home/data2/XintongHu/SBA-Net`、`/home/data2/XintongHu/GeleNet` 和另一路 `/home/data2/XintongHu/SBA-Net_backbone_exp`。旧迁移文件及本机已有 verified_remote_paths.json 只证明此前某次记录；本次没有连接服务器，不确认当前 HEAD、branch、dirty tree、remotes、sibling 目录或迁移是否完成。

本机 `.ssh` 只有 known_hosts，未发现连接配置或私钥；不猜测主机。下一步提供标准库只读检查工具，由现有服务器终端执行，输出到新建 `/tmp` 目录。取得现场报告后才确定数据/区域库路径并接通训练。原始工作树即使有未提交更改也完整保留，不 stash、不 reset、不清理、不在其中 fetch/checkout/commit。

## 基线结果与现有验证边界

固定历史 run：`sbanet_s_eor_normfix_tf030_20261203_061450/train_20261203_065536_retry`，80轮，600测试图。正式 MAE 0.015138125626271638，S 0.8639265113805716，wF 0.7520514408287561，Fmax 0.8199025962508636；完整数值与权重/日志哈希仍以原始归档为准。

已核对新 clone 的原始源码与固定提交相同。本机当前 Python3.10 有 NumPy，但无 PIL、SciPy、torch；本次未安装/升级依赖，未进行真实数据准备、CUDA前向/反向、训练或正式评分。历史源码与旧 run 的联系来自原归档/用户确认，不是现在生成的哈希反向证明旧运行字节。
