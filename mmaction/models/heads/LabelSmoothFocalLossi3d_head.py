import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import normal_init

from ..builder import HEADS, LOSSES
from .base import BaseHead


@LOSSES.register_module()
class LabelSmoothFocalLoss(nn.Module):
    def __init__(self, epsilon=0.1, gamma=0.5, alpha=None, reduction='mean'):
        super().__init__()
        self.epsilon = epsilon
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, pred, target):
        num_classes = pred.size(-1)
        log_probs = F.log_softmax(pred, dim=-1)

        # 保存原始类别索引
        if target.dim() == 1:
            class_indices = target
            target = F.one_hot(class_indices, num_classes=num_classes).float()
        else:
            class_indices = target.argmax(dim=-1)

        # 应用标签平滑
        smooth_target = (1 - self.epsilon) * target + self.epsilon / num_classes

        # 计算交叉熵损失
        ce_loss = - (smooth_target * log_probs).sum(dim=-1)

        # 计算Focal Loss调制因子
        p_t = torch.exp(-ce_loss)
        focal_loss = ((1 - p_t) ** self.gamma) * ce_loss

        # 应用alpha权重
        if self.alpha is not None:
            if isinstance(self.alpha, (float, int)):
                alpha = torch.tensor([self.alpha] * num_classes, device=pred.device)
            elif isinstance(self.alpha, (list, tuple)):
                alpha = torch.tensor(self.alpha, device=pred.device)
            elif isinstance(self.alpha, torch.Tensor):
                alpha = self.alpha.to(pred.device)
            else:
                raise TypeError("Alpha must be float, list, tuple, or tensor.")
            alpha_selected = alpha[class_indices]
            focal_loss = alpha_selected * focal_loss

        # 应用reduction
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


@HEADS.register_module()
class LabelSmoothFocalLossI3DHead(BaseHead):
    """Classification head for I3D with Label Smoothing and Focal Loss.

    Args:
        num_classes (int): Number of classes to be classified.
        in_channels (int): Number of channels in input feature.
        loss_cls (dict): Config for building loss. Defaults to LabelSmoothFocalLoss.
        spatial_type (str): Pooling type in spatial dimension. Default: 'avg'.
        dropout_ratio (float): Probability of dropout layer. Default: 0.5.
        init_std (float): Std value for Initiation. Default: 0.01.
        kwargs (dict, optional): Any keyword argument to initialize the head.
    """

    def __init__(self,
                 num_classes,
                 in_channels,
                 loss_cls=dict(type='LabelSmoothFocalLoss', epsilon=0.1, gamma=2.0, alpha=0.25),
                 spatial_type='avg',
                 dropout_ratio=0.5,
                 init_std=0.01,
                 **kwargs):
        super().__init__(num_classes, in_channels, loss_cls, **kwargs)

        self.spatial_type = spatial_type
        self.dropout_ratio = dropout_ratio
        self.init_std = init_std
        if self.dropout_ratio != 0:
            self.dropout = nn.Dropout(p=self.dropout_ratio)
        else:
            self.dropout = None
        self.fc_cls = nn.Linear(self.in_channels, self.num_classes)

        if self.spatial_type == 'avg':
            self.avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        else:
            self.avg_pool = None

    def init_weights(self):
        """Initialize weights from scratch."""
        normal_init(self.fc_cls, std=self.init_std)

    def forward(self, x):
        """Forward computation.

        Args:
            x (torch.Tensor): Input features.

        Returns:
            torch.Tensor: Classification scores.
        """
        if self.avg_pool is not None:
            x = self.avg_pool(x)
        if self.dropout is not None:
            x = self.dropout(x)
        x = x.view(x.shape[0], -1)
        cls_score = self.fc_cls(x)
        return cls_score