import torch.nn as nn
from mmcv.cnn import normal_init

from ..builder import HEADS
from .base import BaseHead
from .vision_lstm2 import ViLBlockPair


@HEADS.register_module()
class VILSTMHead(BaseHead):
    """Classification head for I3D.

    Args:
        num_classes (int): Number of classes to be classified.
        in_channels (int): Number of channels in input feature.
        loss_cls (dict): Config for building loss.
            Default: dict(type='CrossEntropyLoss')
        spatial_type (str): Pooling type in spatial dimension. Default: 'avg'.
        dropout_ratio (float): Probability of dropout layer. Default: 0.5.
        init_std (float): Std value for Initiation. Default: 0.01.
        kwargs (dict, optional): Any keyword argument to be used to initialize
            the head.
    """

    def __init__(self,
                 num_classes,
                 in_channels,
                 loss_cls=dict(type='CrossEntropyLoss'),
                 spatial_type='avg',
                 dropout_ratio=0.5,
                 init_std=0.01,
                 **kwargs):
        super().__init__(num_classes, in_channels, loss_cls, **kwargs)
        self.in_channels=in_channels
        self.spatial_type = spatial_type
        self.dropout_ratio = dropout_ratio
        self.init_std = init_std
        self.fc1 = nn.Linear(in_channels, in_channels // 2)
        self.fc2 = nn.Linear(in_channels//2, in_channels // 4)

        self.drop = nn.Dropout(0.3)
        self.act = nn.GELU()
        self.vilstm1 = ViLBlockPair(
            dim=1024,
            drop_path=0.3,
            conv_kind='2d',
            seqlens=(4, 49),
            proj_bias=True,
            norm_bias=True,
            num_blocks=2,
            init_weights="original",
        )
        self.vilstm2 = ViLBlockPair(
            dim=1024,
            drop_path=0.3,
            conv_kind='2d',
            seqlens=(4, 49),
            proj_bias=True,
            norm_bias=True,
            num_blocks=2,
            init_weights="original",
        )
        self.vilstm3 = ViLBlockPair(
            dim=1024,
            drop_path=0.3,
            conv_kind='2d',
            seqlens=(4, 49),
            proj_bias=True,
            norm_bias=True,
            num_blocks=2,
            init_weights="original",
        )

        if self.dropout_ratio != 0:
            self.dropout = nn.Dropout(p=self.dropout_ratio)
        else:
            self.dropout = None
        self.fc_cls = nn.Linear(self.in_channels, self.num_classes)

        if self.spatial_type == 'avg':
            # use `nn.AdaptiveAvgPool3d` to adaptively match the in_channels.
            self.avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        else:
            self.avg_pool = None



    def init_weights(self):
        """Initiate the parameters from scratch."""
        normal_init(self.fc_cls, std=self.init_std)

    def forward(self, x):
        """Defines the computation performed at every call.

        Args:
            x (torch.Tensor): The input data.

        Returns:
            torch.Tensor: The classification scores for input samples.
        """

        # b, c, d, h, w = x.shape
        #
        # x = x.permute(0, 2,3,4,1).contiguous()
        # x = self.fc1(x)
        # x = self.act(x)
        # x = self.drop(x)
        # x = self.fc2(x)
        # x = self.act(x)
        # x = self.drop(x)
        #
        # x = x.permute(0, 4, 1, 2, 3).contiguous()


        b1, c1, d1, h1, w1= x.shape
        # 调整输入张量大小并进行转置
        x = x.resize(b1, c1, d1 * h1 * w1)
        x = x.permute(0, 2, 1).contiguous()


        # 遍历所有的 ViLBlockPair 并依次执行
        x = self.vilstm1(x)
        x = self.vilstm2(x)
        x = self.vilstm3(x)
        x = x.permute(0, 2, 1).contiguous()
        x = x.resize(b1 , c1 , d1 , h1 , w1)


        # [N, in_channels//2, 4, 7, 7]
        if self.avg_pool is not None:
            x = self.avg_pool(x)
        # [N, in_channels//2, 1, 1, 1]
        if self.dropout is not None:
            x = self.dropout(x)
        # [N, in_channels//2, 1, 1, 1]
        x = x.view(x.shape[0], -1)
        # [N, in_channels//2]
        cls_score = self.fc_cls(x)
        # [N, num_classes]
        return cls_score