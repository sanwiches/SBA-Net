# B1/R1各三步真实更新：正式80轮前的短程检查

入口tools/namlab/smoke_pair.py只运行两个条件各3次优化器更新，无80轮、resume或自动转正式训练选项。只使用独立SBA-Net-NAMLab。该步骤会真实改变临时模型参数；它与此前零更新check不同，但不写checkpoint，也不将短程权重作为正式初态。

## 前置验收与初始化

已验收67c0ccf真实check，锁见provenance/namlab/accepted_batch_check.lock.json。收到的ZIP缺少原check目录名，入口通过resolved.json和batch_check.json两个哈希在现有runs/check_*中定位匹配报告，记录匹配路径，不编造run名称。

B1/R1各在独立新Python进程启动，复用相同响应GPU、torch1.9.0环境、VGG缓存SHA256 6c64b3138f2f4fcb3bcc4cafde11619c4f440eb1631787e93a682fd88305888a、seed10与既有1400目标缓存。每组重新校验7002份输入/缓存，要求完整初始state_dict SHA256严格等于已验收的7a6aef7d54a52dd21e5ae57bc5b973e33531125d1c2f1b9c4535e97a9f0dac33。不会复用之前check改变过的BatchNorm buffer或另一组更新后的权重。

协议、源码/配置/锁文件哈希、code_commit、组别、原始recipe SHA、样本顺序、GPU和兼容策略均保存。每步保存ID/flip/全部输入tensor指纹、原损失分量、三项辅助BCE、加权项、有效像素、学习率和真实更新次数。结束重新核对原41份源码及三个项目Git状态。

## 三步覆盖策略

此前batch的loss_boundary为0，因此短程检查先按训练ID顺序寻找一张在真实352最近邻缩放后仍含100/150标签的图，放入第一批；其余图用独立seed10的排列补齐12个不重复ID。两组相同，前三批的所有输入指纹与翻转必须完全相同。该顺序只用于smoke覆盖，不是正式80轮shuffle的重放。

第一批必须有正边界像素且原loss_boundary>0。找不到时停止，不重生成边界、不把任意标签改为边界。仅使用冻结边界标签进行覆盖选择，不读取GT或测试集。

## 损失与更新

B1原始涂鸦系数1，辅项系数0/0/0；R1原始系数仍1，辅项0.10/0.15/0.25。两组都走已验收的数据adapter和原AST损失段，保留edge、0.3smooth、LSC的实际计算。B1也读取相同辅助缓存以保持数据/RNG路径一致，但其梯度权重为0。

采用原parser_optimizer返回的Adam lr1e-4、weight_decay5e-4，无新增梯度裁剪。每步先检查损失与unscale后的梯度有限，再GradScaler.step/update，要求实际optimizer.step成功计数增加1；跳步、不足3步、非有限参数均失败。三步都视为epoch1子集，不调用原本epoch>=20才进入的学习率日程，学习率保持1e-4。

最后必须确认参数指纹已改变；B1/R1初态相同、每个输入batch相同、首步更新前原始损失在1e-5/1e-7容差内一致。两组后续损失不要求相同，因为参数已按不同目标更新；不据3步损失大小比较方法性能。

## GPU、输出与回传

auto保留显式CUDA_VISIBLE_DEVICES；未限定时用nvidia-smi筛选空闲至少23000MiB候选并隔离探测。这一门槛依据已验收check约20.63GiB峰值留出余量，不重置显卡。选定后两组顺序使用同一可见设备，不在组间重新挑卡。失败即停止并保留新run。

输出仅在runs/smoke_pair_UTC时间戳_随机码，含protocol.json、gpu_selection.json和B1/R1各自config/status/steps.jsonl/summary/git_states。两个真实更新子进程均结束后，父进程核验配对条件，成功打印PAIRED_THREE_STEP_SMOKE: PASS和RETURN_REVIEW_ZIP，审阅包不含模型、数据或缓存。失败同样输出小型failure ZIP，保留已执行更新的诊断。

成功后回传smoke_pair_review.zip。审阅通过再实现并冻结80轮独立训练入口，正式训练从验收初态重新开始，继续全1400训练、固定epoch80评价；短程结果不替代正式训练或显著性指标。

## 本地检查范围

本地完整40项检查39通过，1项因缺OpenCV跳过；新增9项针对性检查再次通过。真实CPU Adam更新3次并改变参数，正边界缺失/非有限损失/GradScaler跳步会在对应阶段拒绝，更新计数精确且不会额外消耗第4批；配对输入错位会拒绝；用已知元数据哈希定位check目录。原41份源码未变，新文件通过Python3.8语法解析。本地使用torch2.8 CPU夹具，真实torch1.9/CUDA两组短程仍待服务器执行。
