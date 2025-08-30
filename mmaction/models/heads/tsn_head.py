import torch
import torch.nn as nn
from mmcv.cnn import normal_init
from ..builder import HEADS
from .base import AvgConsensus, BaseHead
from torch.nn import functional as F

@HEADS.register_module()
class TSNHead(BaseHead):
    """Class head for TSN with Label Smoothing"""

    def __init__(self,
                 num_classes,
                 in_channels,
                 loss_cls=dict(type='CrossEntropyLoss'),
                 spatial_type='avg',
                 consensus=dict(type='AvgConsensus', dim=1),
                 dropout_ratio=0.4,
                 init_std=0.01,
                 label_smooth_eps=0.1,  # 新增平滑标签的超参数
                 **kwargs):
        super().__init__(num_classes, in_channels, loss_cls=loss_cls, **kwargs)

        self.spatial_type = spatial_type
        self.dropout_ratio = dropout_ratio
        self.init_std = init_std
        self.label_smooth_eps = label_smooth_eps  # 保持 Label Smoothing 的参数

        consensus_ = consensus.copy()

        consensus_type = consensus_.pop('type')
        if consensus_type == 'AvgConsensus':
            self.consensus = AvgConsensus(**consensus_)
        else:
            self.consensus = None

        if self.spatial_type == 'avg':
            self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        else:
            self.avg_pool = None

        if self.dropout_ratio != 0:
            self.dropout = nn.Dropout(p=self.dropout_ratio)
        else:
            self.dropout = None
        self.fc_cls = nn.Linear(self.in_channels, self.num_classes)

    def init_weights(self):
        """Initiate the parameters from scratch."""
        normal_init(self.fc_cls, std=self.init_std)

    def forward(self, x, num_segs=8, label=None):
        """Defines the computation performed at every call.

        Args:
            x (torch.Tensor): The input data.
            num_segs (int): Number of segments into which a video is divided.
            label (torch.Tensor): The ground truth labels for computing loss.

        Returns:
            torch.Tensor: The classification scores for input samples.
        """
        # [N * num_segs, in_channels, 7, 7]
        if self.avg_pool is not None:
            x = self.avg_pool(x)
            # [N * num_segs, in_channels, 1, 1]
        x = x.reshape((-1, num_segs) + x.shape[1:])
        # [N, num_segs, in_channels, 1, 1]
        x = self.consensus(x)
        # [N, 1, in_channels, 1, 1]
        x = x.squeeze(1)
        # [N, in_channels, 1, 1]
        if self.dropout is not None:
            x = self.dropout(x)
            # [N, in_channels, 1, 1]
        x = x.view(x.size(0), -1)
        # [N, in_channels]
        cls_score = self.fc_cls(x)
        # [N, num_classes]

        # 如果提供了标签，则计算损失
        if label is not None:
            loss = self.compute_loss(cls_score, label)
            return cls_score, loss

        return cls_score

    def compute_loss(self, cls_score, label):
        """计算 Label Smoothing 损失"""
        # 使用 Label Smoothing 来调整目标标签
        label = label.float()
        num_classes = cls_score.size(1)

        # 创建平滑标签
        one_hot = torch.zeros_like(cls_score).scatter_(1, label.unsqueeze(1), 1)
        smooth_label = one_hot * (1 - self.label_smooth_eps) + (1 - one_hot) * self.label_smooth_eps / (num_classes - 1)

        # 计算交叉熵损失
        log_probs = F.log_softmax(cls_score, dim=1)
        loss = (-smooth_label * log_probs).mean()

        return loss