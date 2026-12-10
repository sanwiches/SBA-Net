# CAM 引入 NAMLab 线

[返回七条实验线总览](README.md)

统一标识：`namlab-cam`。核对日期：2026-12-10（北京时间）。

## 实际范围

代码和诊断归档位于`experiment/namlab-pseudolabel-20261204`。本线研究CAM／置信图／CRF／边界标签生成路径中的NAMLab区域候选，与训练时附加区域BCE的实验分开。

## 已完成证据

已归档输入检查、原CAM失效溯源、空间响应审阅、候选预览及固定权重CPU复演工具。六图诊断中，三张非零CAM响应在原CRF步骤后消失，两张的CAM本身已全零；不能把这些样本现象外推为全部图像的统一成因。

候选设计为：C0原标签、C1仅去CRF、C2点级涂鸦保护、N1区域冲突撤回为不确定。N1−C2才用于隔离该区域候选的增量。

## 完成状态与结果边界

现有归档没有证明本线完成新的80轮主网训练或600图正式SOD评价。旧复现指标及继承目录中的训练日志属于历史材料，不归作CAM＋NAMLab的新效果。候选预览通过也不等于语义质量验收或训练收益。

区域候选不能创造全零CAM中缺失的定位证据。下一步先核对原始CAM位置和涂鸦矛盾，再决定候选标签是否进入受控训练。

## 代码与证据

- [CAM候选设计、空间复核与复演资料](https://github.com/sanwiches/SBA-Net/tree/9f73e420d465cac46d91ffe7f11e415aba1150b1/docs/experiments/namlab)
- [原CAM失效路径的已归档诊断](https://github.com/sanwiches/SBA-Net/blob/9f73e420d465cac46d91ffe7f11e415aba1150b1/docs/experiments/namlab/cam_trace_20261205/REPORT.md)
