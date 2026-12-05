# NAMLab 输入与层级小样本检查

服务器独立 clone 已由用户回报确认，源码和历史权重/指标/日志哈希已核实。下一阶段仍只检查输入，不改写 CAM 或 Boundary，不生成区域扩展标签，不接入训练损失。

## 输入依据

固定参考同级区域实验的提交 `2e7232043bcf40d78bb54e51d504191a75a3a0e6` 中输入清单，Git blob 为 `467fa2c556a4d68eae81f6192d8cb01ecb440b18`。工具在服务器通过 git show 只读取得该对象，不切换或更新其他项目。它提供迁移后的数据/边界路径及逐文件哈希，区域库仍是“1400 文件、内容待核查”的候选。

CAM 和 cam_vis 候选来自固定边界库的同级目录，依据原完整预处理启动器的输出布局推导；尚未把推导路径当成已验证路径。全部 image、scribble、gray、boundary、MAT、CAM、cam_vis 的 ID 集合必须与 1400 张 train.txt 严格相等，否则停止，不自动搜索替代库。

## 检查范围

先核对本轮 clone 和原基线的 14 个冻结源码/配置 SHA256。复核训练清单与 mean/std 哈希；全部目录仅检查 ID 集合。按 seed=20261204 从训练 ID 固定抽取 6 张，每张检查：

- 图像/涂鸦/gray/冻结边界与已有清单的逐文件 SHA256；读取并解码同一份字节。
- 涂鸦三通道一致，编码为 0 未知、1 前景、2 背景；置信标签为 0/1/255；边界为 0/50/100/150/200。
- MAT 的 segs 为 1xL 或 Lx1 cell，每一层均为原图 HxW、有限、非负、整数值的区域编号。不转置、不缩放、不反转层序来掩盖错误。
- 每层区域数量/面积、种子冲突/无种子区域、原 CAM 置信标签在区域内混合情况。
- **全部相邻层的嵌套关系**：细层每个区域必须只对应一个粗层区域；区域数非递减本身不足以证明嵌套。
- 原始 CAM 的文件 SHA256，暂不反序列化含 Torch 对象的 NPY。此步骤不修改数值，也不冒充已检查 CAM 张量内容。

6 张随机训练图不保证覆盖背景、无涂鸦、细长目标等全部验收场景；后续还需补充有依据的专项样本。小样本通过不等于全部 1400 份 MAT 内容通过。

## 输出和可视化

输出仅写本轮项目 ignored results/ 中全新目录，默认带 UTC 时间与随机后缀；拒绝复用或路径穿越。保留 resolved_inputs.json、selection.json、per_image.json、summary.json、status.json、visuals/index.json 和 6 张 PNG。读取失败时保存失败状态和已完成记录，不删除现场。

每张对照图依次展示 RGB、原涂鸦、原 CAM 置信图、原边界编码，以及首/中/末 cell 的区域轮廓。首中末仅用于展示，不作为融合层级决定。涂鸦前景红/背景绿；置信图未知为灰；边界内部 0 深灰、50 浅灰，100 洋红、150 黄、200 棕；区域轮廓为青色，其含义是外观分区。没有测试 GT 或新语义目标。

原输入和原 Git/源码状态只读，结束时复核前后状态。统计结果会明确区分 1400 个 ID 全部对应与仅 6 张内容已检查，所有派生产物记录 SHA256。

## 运行与验证边界

使用已有、实际存在且具有 NumPy/OpenCV/SciPy 的环境，不安装或升级依赖。记录中的解释器候选为 `/home/data2/XintongHu/GeleNet/envs/sbanet_repro/bin/python`；命令必须先检查它存在。缺失时停止并返回实际环境位置。

```bash
"$PY" -B -X utf8 tools/namlab/check_pseudolabel_inputs.py --sample 6
```

PASS 后返回 summary.json、visuals/index.json 和 6 张图；失败返回终端错误与该目录 status.json。当前电脑仅有 NumPy，可执行合同测试；没有 OpenCV/SciPy 或真实 MAT，真实解码、读取和图像输出必须由服务器运行验证。

本步骤不选择融合公式，不将同级区域实验的辅助 loss 或分位层策略迁入本轮。

## 小样本 PASS 后的回传

用户回报显示固定 6 张样本各 60 层且全部相邻层嵌套通过，但本会话尚未收到逐图统计和图片。无需重跑原检查，使用 export_input_review.py --run <已有运行目录> 导出已生成结果。

导出器只依赖 Python 标准库，读取 summary/status/selection/per_image/resolved_inputs/original_state 和 visuals/index，逐张校验图片 SHA256。仅把这些元数据、索引中的 PNG 和新的 review_manifest.json 写入 ignored results/ 下全新 ZIP，打印 ZIP 路径与 SHA256；不复制数据集、权重、MAT 或批量 CAM，不改变旧 run。已有 ZIP、失败状态、图片校验失败或越界路径会停止。

上传 ZIP 后，再进行图片和冲突统计审阅。导出完成不等于视觉验收完成，也不表示已确定融合规则。

## 2026-12-05 语义质量门槛

实际审阅六张图后，确认五张有前景涂鸦的样本，其置信图和边界仍全部为0。原 PASS 仅为结构/编码/层级通过，不是伪标签语义质量通过。新版检查器在 summary 中独立给出 structural_validation 和 semantic_quality_gate；255不计为确定背景，无涂鸦不当作背景真值。当前先按 CAM_ORIGIN_AUDIT.md 做只读溯源，不重跑已有六图检查，不改变其旧记录。
