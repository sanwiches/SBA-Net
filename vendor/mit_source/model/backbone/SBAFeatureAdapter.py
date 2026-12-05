"""Five-stage MiT-B1 + SpatialPath encoder interface for the existing SBA-Net.

The MiT encoder receives the verified ImageNet-1K checkpoint. SpatialPath,
channel projections and the deep fusion layer are newly initialized modules.
No global apply/init call is made after loading the pretrained encoder.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.backbone.MiT_B1 import MiT_B1
from model.backbone.SpatialPath import SpatialPath

__all__ = ['SBAFeatureAdapter']


def conv_bn_relu(in_channels, out_channels, kernel_size):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,
                  padding=kernel_size // 2, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class SBAFeatureAdapter(nn.Module):
    """Return (x0, x1, x2, x3, x4), matching SBA-Net's VGG interface.

    A local pretrained_path is required. Input is NCHW RGB, with H and W
    at least 32 and divisible by 16, as required by the original decoder's
    repeated fixed-factor two upsampling. MiT itself can accept other sizes.
    """
    out_channels = (64, 128, 256, 512, 512)
    reductions = (1, 2, 4, 8, 16)

    def __init__(self, pretrained_path, drop_path_rate=0.1):
        super().__init__()
        if pretrained_path is None:
            raise ValueError('A local ImageNet-1K pretrained_path is required')
        self.spatial = SpatialPath()
        self.mit = MiT_B1(pretrained=pretrained_path, drop_path_rate=drop_path_rate)
        self.project_stage1 = conv_bn_relu(64, 256, kernel_size=1)
        self.project_stage2 = conv_bn_relu(128, 512, kernel_size=1)
        self.project_stage3 = conv_bn_relu(320, 512, kernel_size=1)
        self.project_stage4 = conv_bn_relu(512, 512, kernel_size=1)
        self.fuse = conv_bn_relu(512, 512, kernel_size=3)
        # These new modules use their normal PyTorch initialization.
        # Applying an initializer to self would reset the loaded MiT weights.

    def forward(self, image):
        if not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[1] != 3:
            raise ValueError('SBAFeatureAdapter expects an NCHW RGB tensor')
        height, width = image.shape[-2:]
        if height < 32 or width < 32 or height % 16 or width % 16:
            raise ValueError('SBA-Net requires H/W >= 32 and divisible by 16')
        x0, x1 = self.spatial(image)
        stage1, stage2, stage3, stage4 = self.mit(image)
        x2 = self.project_stage1(stage1)
        x3 = self.project_stage2(stage2)
        deep_detail = self.project_stage3(stage3)
        deep_context = self.project_stage4(stage4)
        deep_context = F.interpolate(
            deep_context, size=deep_detail.shape[-2:],
            mode='bilinear', align_corners=False,
        )
        x4 = self.fuse(deep_detail + deep_context)
        return x0, x1, x2, x3, x4
