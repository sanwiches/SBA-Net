"""SBA-Net decoder accepting the common five-stage encoder adapter.

The original decoder and boundary branch are retained from the supplied
SSBANet_Vgg16 source. Only encoder construction and feature extraction change.
Training may checkpoint common high-resolution blocks to save activations.
Input gradients are not requested because the Canny path converts to NumPy.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from activation_checkpoint import checkpoint_call
from model.modules.model_libs import Edge_Module, _AtrousSpatialPyramidPoolingModule, RCAB, Conv3x3, Classifier, DoubleAttentionModule, BoundaryEnhancementModule, RFB_modified, Dense_Aggregation_input_3

class SBANet(nn.Module):

    def __init__(self, backbone, channel=32, memory_checkpointing=False):
        super().__init__()
        if channel != 32:
            raise ValueError('The original decoder requires channel=32')
        self.backbone = backbone
        self.memory_checkpointing = memory_checkpointing
        self.relu = nn.ReLU(inplace=True)
        self.dense_agg_3 = Dense_Aggregation_input_3(channel * 2)
        self.edge_lager = Edge_Module()
        self.aspp = _AtrousSpatialPyramidPoolingModule(192, 64, output_stride=16)
        self.rcab_feat = RCAB(channel * 6)
        self.sal_conv = nn.Conv2d(1, channel, kernel_size=3, padding=1, bias=False)
        self.edge_conv = nn.Conv2d(1, channel, kernel_size=3, padding=1, bias=False)
        self.rcab_sal_edge = RCAB(channel * 2)
        self.aspp_conv = nn.Conv2d(384, 64, kernel_size=1, bias=False)
        self.agg1_conv = Conv3x3(192, 64)
        self.rcab_agg1 = RCAB(64)
        self.agg2_conv = Conv3x3(192, 64)
        self.rcab_agg2 = RCAB(64)
        self.agg3_conv = Conv3x3(192, 64)
        self.rcab_agg3 = RCAB(64)
        self.agg4_conv = Conv3x3(192, 64)
        self.rcab_agg4 = RCAB(64)
        self.final_sal_seg = nn.Sequential(Conv3x3(channel * 2, channel), Conv3x3(channel, channel), Classifier(channel, 1))
        self.fuse_semantic_boundary = nn.Conv2d(2, 1, kernel_size=1, padding=0, bias=False)
        self.fused_edge_sal = nn.Conv2d(64, 1, kernel_size=3, padding=1, bias=False)
        self.rfb0 = RFB_modified(64, 64)
        self.rfb1 = RFB_modified(128, 64)
        self.rfb2 = RFB_modified(256, 64)
        self.rfb3 = RFB_modified(512, 64)
        self.rfb4 = RFB_modified(512, 64)
        self.DA0 = DoubleAttentionModule(64, channel)
        self.DA1 = DoubleAttentionModule(64, channel)
        self.BEM = BoundaryEnhancementModule(in_chs=3, out_chs=channel)
        self.fc_boundary_out = nn.Conv2d(channel * 3, 1, 1, bias=True)

    def _finish_saliency(self, agg3, x0_rbf, aspp_out):
        agg3_up = F.interpolate(agg3, x0_rbf.size()[2:], mode='bilinear', align_corners=True)
        aspp_out_up = F.interpolate(aspp_out, x0_rbf.size()[2:], mode='bilinear', align_corners=True)
        agg3 = self.agg4_conv(torch.cat((agg3_up, x0_rbf, aspp_out_up), 1))
        agg4 = self.rcab_agg4(agg3)
        return self.final_sal_seg(agg4)

    def forward(self, x):
        x_size = x.size()
        checkpointing = self.memory_checkpointing and self.training
        (x0, x1, x2, x3, x4) = self.backbone(x)
        x0_rbf = checkpoint_call(self.rfb0, (self.rfb0,), x0, enabled=checkpointing)
        x1_rbf = checkpoint_call(self.rfb1, (self.rfb1,), x1, enabled=checkpointing)
        x2_rbf = self.rfb2(x2)
        x3_rbf = self.rfb3(x3)
        x4_rbf = self.rfb4(x4)
        da0 = self.DA0(x0_rbf)
        da1 = self.DA1(x1_rbf)
        da0_ = F.interpolate(da0, x_size[2:], mode='bilinear', align_corners=True)
        da1_ = F.interpolate(da1, x_size[2:], mode='bilinear', align_corners=True)
        bem_out = checkpoint_call(self.BEM, (self.BEM,), x, enabled=checkpointing)
        boundary_out = self.fc_boundary_out(torch.cat((da0_, da1_, bem_out), dim=1))
        boundary_out_s = torch.sigmoid(boundary_out)
        da3 = self.dense_agg_3(x2_rbf, x3_rbf, x4_rbf)
        aspp_out = self.aspp(da3, boundary_out_s)
        aspp_out = self.aspp_conv(aspp_out)
        x4_rbf_up = F.interpolate(x4_rbf, x3_rbf.size()[2:], mode='bilinear', align_corners=True)
        aspp_out_up = F.interpolate(aspp_out, x3_rbf.size()[2:], mode='bilinear', align_corners=True)
        agg1 = self.agg1_conv(torch.cat((x4_rbf_up, x3_rbf, aspp_out_up), 1))
        agg1 = self.rcab_agg1(agg1)
        agg1_up = F.interpolate(agg1, x2_rbf.size()[2:], mode='bilinear', align_corners=True)
        aspp_out_up = F.interpolate(aspp_out, x2_rbf.size()[2:], mode='bilinear', align_corners=True)
        agg2 = self.agg2_conv(torch.cat((agg1_up, x2_rbf, aspp_out_up), 1))
        agg2 = self.rcab_agg2(agg2)
        agg2_up = F.interpolate(agg2, x1_rbf.size()[2:], mode='bilinear', align_corners=True)
        aspp_out_up = F.interpolate(aspp_out, x1_rbf.size()[2:], mode='bilinear', align_corners=True)
        agg3 = self.agg3_conv(torch.cat((agg2_up, x1_rbf, aspp_out_up), 1))
        agg3 = self.rcab_agg3(agg3)
        sal = checkpoint_call(self._finish_saliency,
                              (self.agg4_conv, self.rcab_agg4, self.final_sal_seg),
                              agg3, x0_rbf, aspp_out, enabled=checkpointing)
        return (boundary_out, sal)
