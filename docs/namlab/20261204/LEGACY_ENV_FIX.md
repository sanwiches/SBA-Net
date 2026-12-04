# PyTorch1.9环境兼容修复

## 已发生的失败

用户终端报告check_20261204T124206Z_428fbc84在4171e28执行，健康候选GPU小矩阵检查通过，7002份输入与缓存哈希通过。随后导入原Trainer时，torch.utils.tensorboard报AttributeError: module distutils has no attribute version。没有走到VGG构造、模型forward/backward或优化器更新。两份附件内容相同，只登记一次失败run，保留原目录。

环境记录明确为torch1.9.0+cu111、torchvision0.10.0+cu111、tensorboard2.14.0，见原docs/migration/20261203_171102/sbanet_repro_requirements.txt。上一版入口仅在较新本地PyTorch验证，对旧环境适配不完整。

## 最小修复

namlab/compat.py在导入原Trainer前，以与旧TensorBoard相同的from setuptools import distutils取得父模块，显式导入它的version子模块；缓存子模块已存在而父属性缺失时只恢复该属性。保留原LooseVersion类，不替换解析器，不安装/升级依赖，不改原Trainer或环境文件。兼容操作与实际环境在模型构造前单独落盘，失败也保留诊断。

另修正已有入口向torch.load传weights_only=True的版本不兼容：按函数签名判断；旧版仅对已有本地VGG缓存传map_location=cpu，新版才传weights_only=True。两者均记录实际策略，保留文件哈希及feature tensor检查，遇到损坏直接失败，不以捕获加载异常后换模式重试。

已查核PyTorch1.9官方源码：tensorboard/__init__.py确实直接解引用distutils.version；serialization.load没有显式weights_only参数；torch.testing.assert_close已在1.9存在，因此原张量比较实现保留。原边界/涂鸦/平滑/LSC与辅助权重、数据增强及检查断言阈值均不变。

## 验证与限制

本地31项检查30通过，1项因缺OpenCV跳过。新增回归直接复现原TensorBoard的同一导入表达式并验证修复；验证1.9式load签名不接收weights_only、新版仍请求weights_only、真实小tensor文件往返，以及加载异常不隐藏。Python3.8语法解析通过，原41份源码/配置SHA256未变。未在本机安装PyTorch1.9；真实服务器/GPU重跑仍待用户执行。

重新更新独立项目并运行原check_real_batch入口即可。会创建全新check目录，复用原1400辅助缓存，不删除失败目录、不启动训练。成功审阅包新增runtime_environment.json与import_compatibility.json；若失败回传末尾输出及failure.json或launcher_failure.json。

## 核对的主来源

- https://github.com/pytorch/pytorch/blob/v1.9.0/torch/utils/tensorboard/__init__.py
- https://github.com/pytorch/pytorch/blob/v1.9.0/torch/serialization.py
- https://github.com/pytorch/pytorch/blob/v1.9.0/torch/testing/_asserts.py
