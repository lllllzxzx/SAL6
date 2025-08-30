##+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
## Created by: Hang Zhang
## ECE Department, Rutgers University
## Email: zhang.hang@rutgers.edu
## Copyright (c) 2017
##
## This source code is licensed under the MIT-style license found in the
## LICENSE file in the root directory of this source tree
##+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

"""Encoding Custermized NN Module"""
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.autograd import Variable

torch_ver = torch.__version__[:3]

__all__ = ['GlobalAvgPool', 'GramMatrix',
           'View', 'Sum', 'Mean', 'Normalize', 'ConcurrentModule',
           'PyramidPooling', 'StripPooling']
# (N, C, H, W)_(N, C)
class GlobalAvgPool(nn.Module):
    def __init__(self):
        """Global average pooling over the input's spatial dimensions"""
        super(GlobalAvgPool, self).__init__()

    def forward(self, inputs):
        return F.adaptive_avg_pool3d(inputs, 1).view(inputs.size(0), -1)



class GramMatrix(nn.Module):
    r""" Gram Matrix for a 4D convolutional featuremaps as a mini-batch

    .. math::
        \mathcal{G} = \sum_{h=1}^{H_i}\sum_{w=1}^{W_i} \mathcal{F}_{h,w}\mathcal{F}_{h,w}^T
    """
    def forward(self, y):
        (b, ch,d, h, w) = y.size()
        features = y.view(b, ch,d* w * h)
        features_t = features.transpose(1, 2)
        gram = features.bmm(features_t) / (ch *d* h * w)
        return gram

class View(nn.Module):
    """Reshape the input into different size, an inplace operator, support
    SelfParallel mode.
    """
    def __init__(self, *args):
        super(View, self).__init__()
        if len(args) == 1 and isinstance(args[0], torch.Size):
            self.size = args[0]
        else:
            self.size = torch.Size(args)

    def forward(self, input):
        return input.view(self.size)


class Sum(nn.Module):
    def __init__(self, dim, keep_dim=False):
        super(Sum, self).__init__()
        self.dim = dim
        self.keep_dim = keep_dim

    def forward(self, input):
        return input.sum(self.dim, self.keep_dim)


class Mean(nn.Module):
    def __init__(self, dim, keep_dim=False):
        super(Mean, self).__init__()
        self.dim = dim
        self.keep_dim = keep_dim

    def forward(self, input):
        return input.mean(self.dim, self.keep_dim)


class Normalize(nn.Module):
    r"""Performs :math:`L_p` normalization of inputs over specified dimension.

    Does:

    .. math::
        v = \frac{v}{\max(\lVert v \rVert_p, \epsilon)}

    for each subtensor v over dimension dim of input. Each subtensor is
    flattened into a vector, i.e. :math:`\lVert v \rVert_p` is not a matrix
    norm.

    With default arguments normalizes over the second dimension with Euclidean
    norm.

    Args:
        p (float): the exponent value in the norm formulation. Default: 2
        dim (int): the dimension to reduce. Default: 1
    """
    def __init__(self, p=2, dim=1):
        super(Normalize, self).__init__()
        self.p = p
        self.dim = dim

    def forward(self, x):
        return F.normalize(x, self.p, self.dim, eps=1e-8)

class ConcurrentModule(nn.ModuleList):
    r"""Feed to a list of modules concurrently.
    The outputs of the layers are concatenated at channel dimension.

    Args:
        modules (iterable, optional): an iterable of modules to add
    """
    def __init__(self, modules=None):
        super(ConcurrentModule, self).__init__(modules)

    def forward(self, x):
        outputs = []
        for layer in self:
            outputs.append(layer(x))
        return torch.cat(outputs, 1)

class PyramidPooling(nn.Module):
    """
    Reference:
        Zhao, Hengshuang, et al. *"Pyramid scene parsing network."*
    """
    def __init__(self, in_channels, norm_layer):
        super(PyramidPooling, self).__init__()
        self.pool1 = nn.AdaptiveAvgPool3d(1)
        self.pool2 = nn.AdaptiveAvgPool3d(2)
        self.pool3 = nn.AdaptiveAvgPool3d(3)
        self.pool4 = nn.AdaptiveAvgPool3d(4)

        out_channels = int(in_channels/4)
        self.conv1 = nn.Sequential(nn.Conv3d(in_channels, out_channels, 1, bias=False),
                                norm_layer(out_channels),
                                nn.ReLU(True))
        self.conv2 = nn.Sequential(nn.Conv3d(in_channels, out_channels, 1, bias=False),
                                norm_layer(out_channels),
                                nn.ReLU(True))
        self.conv3 = nn.Sequential(nn.Conv3d(in_channels, out_channels, 1, bias=False),
                                norm_layer(out_channels),
                                nn.ReLU(True))
        self.conv4 = nn.Sequential(nn.Conv3d(in_channels, out_channels, 1, bias=False),
                                norm_layer(out_channels),
                                nn.ReLU(True))
        # bilinear interpolate options


    def forward(self, x):
        _, _,d, h, w = x.size()
        feat1 = F.interpolate(self.conv1(self.pool1(x)), (d,h, w), mode='trilinear', align_corners= True)
        feat2 = F.interpolate(self.conv2(self.pool2(x)), (d,h, w), mode='trilinear', align_corners= True)
        feat3 = F.interpolate(self.conv3(self.pool3(x)), (d,h, w), mode='trilinear', align_corners= True)
        feat4 = F.interpolate(self.conv4(self.pool4(x)), (d,h, w), mode='trilinear', align_corners= True)
        return torch.cat((x, feat1, feat2, feat3, feat4), 1)


class StripPooling(nn.Module):
    def __init__(self, in_channels, pool_size, norm_layer):
        super().__init__()
        # 三维池化层定义
        self.pool1 = nn.AdaptiveAvgPool3d(pool_size[0])  # 金字塔池化分支1
        self.pool2 = nn.AdaptiveAvgPool3d(pool_size[1])  # 金字塔池化分支2
        self.pool3 = nn.AdaptiveAvgPool3d((1, None, None))  # 深度条带池化
        self.pool4 = nn.AdaptiveAvgPool3d((None, 1, None))  # 高度条带池化
        self.pool5 = nn.AdaptiveAvgPool3d((None, None, 1))  # 宽度条带池化

        # 通道压缩
        inter_channels = in_channels

        # 分支1卷积组（处理金字塔池化）
        self.conv1_1 = nn.Sequential(
            nn.Conv3d(in_channels, inter_channels, kernel_size=1, bias=False),
            norm_layer(inter_channels),
            nn.ReLU(inplace=True)
        )

        # 分支2卷积组（处理条带池化）
        self.conv1_2 = nn.Sequential(
            nn.Conv3d(in_channels, inter_channels, kernel_size=1, bias=False),
            norm_layer(inter_channels),
            nn.ReLU(inplace=True)
        )

        # 三维卷积层定义
        self.conv2_0 = nn.Sequential(
            nn.Conv3d(inter_channels, inter_channels, kernel_size=3, padding=1, bias=False),
            norm_layer(inter_channels)
        )
        self.conv2_1 = nn.Sequential(
            nn.Conv3d(inter_channels, inter_channels, kernel_size=3, padding=1, bias=False),
            norm_layer(inter_channels)
        )
        self.conv2_2 = nn.Sequential(
            nn.Conv3d(inter_channels, inter_channels, kernel_size=3, padding=1, bias=False),
            norm_layer(inter_channels)
        )
        # 条带方向卷积（深度、高度、宽度）
        self.conv2_3 = nn.Sequential(
            nn.Conv3d(inter_channels, inter_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False),
            norm_layer(inter_channels)
        )
        self.conv2_4 = nn.Sequential(
            nn.Conv3d(inter_channels, inter_channels, kernel_size=(3, 1, 3), padding=(1, 0, 1), bias=False),
            norm_layer(inter_channels)
        )
        self.conv2_5 = nn.Sequential(
            nn.Conv3d(inter_channels, inter_channels, kernel_size=(3, 3, 1), padding=(1, 1, 0), bias=False),
            norm_layer(inter_channels)
        )
        # 特征融合层
        self.conv3 = nn.Sequential(
            nn.Conv3d(inter_channels, in_channels, kernel_size=1, bias=False),
            norm_layer(in_channels)
        )

        # 上采样参数


    def forward(self, x):
        N, C, D, H, W = x.size()


        # 分支1: 金字塔池化路径
        # x1 = self.conv1_1(x)
        # x2_1 = self.conv2_0(x1)
        # x2_2 = F.interpolate(self.conv2_1(self.pool1(x1)), (D, H, W), mode='trilinear', align_corners= True)
        # x2_3 = F.interpolate(self.conv2_2(self.pool2(x1)), (D, H, W), mode='trilinear', align_corners= True)

        # 分支2: 条带池化路径
        x2 = self.conv1_2(x)

        x2_4 = F.interpolate(self.conv2_3(self.pool3(x2)), (D, H, W), mode='trilinear', align_corners= True)  # 深度条带
        x2_5 = F.interpolate(self.conv2_4(self.pool4(x2)), (D, H, W), mode='trilinear', align_corners= True)  # 高度条带
        x2_6 = F.interpolate(self.conv2_5(self.pool5(x2)), (D, H, W), mode='trilinear', align_corners= True)  # 宽度条带






        # 特征融合
        # x1_branch = self.conv2_0(F.relu(x2_1 + x2_2 + x2_3))

        x2_branch =F.relu(x2_4 + x2_5 + x2_6)



        # 通道恢复与残差连接
        # out = self.conv3(torch.cat([x1_branch, x2_branch], dim=1))
        out = self.conv3(x2_branch)


        return F.relu(x + out)