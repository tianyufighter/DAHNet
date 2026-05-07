import torch
import torch.nn as nn
from timm.layers import weight_init


class SELayer(nn.Module):

    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        out = channel // reduction
        if out == 0:
            out = 1
        self.fc = nn.Sequential(
            nn.Linear(channel, out, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(out, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class COS2M(nn.Module):
    def __init__(self, input_channels, output_channels):
        super(COS2M, self).__init__()
        self.point_wise = nn.Conv2d(input_channels, output_channels, kernel_size=1, padding=0, bias=False)
        self.depth_wise = nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1, groups=output_channels,
                                    bias=False)
        self.conv3D = nn.Conv3d(in_channels=1, out_channels=1, kernel_size=(3, 1, 1), padding=(1, 0, 0),
                                stride=(1, 1, 1), bias=False)

    def forward(self, x):
        x_1 = self.point_wise(x)
        spatial = self.depth_wise(x_1)
        # DSC
        x_3 = x_1.unsqueeze(1)
        x_3= self.conv3D(x_3)
        spectral = x_3.squeeze(1)

        x = torch.cat((spectral, spatial), dim=1)

        return x


class NPAF(nn.ReLU):
    def __init__(self, dim, act_num=1):
        super(NPAF, self).__init__()
        self.act_num = act_num
        self.dim = dim
        self.weight = torch.nn.Parameter(torch.randn(dim, 1, act_num * 2 + 1, act_num * 2 + 1))
        self.bias = None
        self.bn = nn.BatchNorm2d(dim, eps=1e-6)
        weight_init.trunc_normal_(self.weight, std=.02)

    def forward(self, x):
        return self.bn(torch.nn.functional.conv2d(
            super(NPAF, self).forward(x),
            self.weight, padding=self.act_num, groups=self.dim))


class MixTitos(nn.Module):
    def __init__(self, input_channel, output_channel, dropout=True):
        super().__init__()
        self.use_dropout = dropout
        if dropout:
            self.dropout = nn.Dropout(p=0.4)
        self.ssfe = COS2M(input_channel, 16)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU()

        self.ssfe2 = COS2M(32, 16)
        self.bn2 = nn.BatchNorm2d(32)
        self.act1 = NPAF(32)
        self.se0 = SELayer(32)

        self.spectral_conv = nn.Conv2d(16, 9, kernel_size=1, stride=1, padding=0, bias=False)
        self.spectral_bn = nn.BatchNorm2d(9)
        self.spectral_act = NPAF(9)
        self.spectral_se = SELayer(9)
        self.spectral_squeeze = nn.Conv2d(9, output_channel, kernel_size=1, stride=1, padding=0)

        self.spatial_conv = nn.Conv2d(16, 9, kernel_size=3, stride=1, padding=1, bias=False)
        self.spatial_bn = nn.BatchNorm2d(9)
        self.spatial_act = NPAF(9)
        self.spatial_se = SELayer(9)
        self.spatial_squeeze = nn.Conv2d(9, output_channel, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x1 = self.ssfe(x)
        x1 = self.bn1(x1)
        x1 = self.relu(x1)

        x2 = self.ssfe2(x1)
        x2 = self.bn2(x2)
        x2 = self.act1(x2)
        x2 = self.se0(x2)

        _, C2, H2, W2 = x2.shape
        ch2 = C2//2
        spectral = x2[:, :ch2, :, :]
        spatial = x2[:, ch2:, :, :]

        spectral = self.spectral_conv(spectral)
        spectral = self.spectral_bn(spectral)
        spectral = self.spectral_act(spectral)
        spectral=self.spectral_se(spectral)
        if self.use_dropout:
            spectral = self.dropout(spectral)
        spectral = self.spectral_squeeze(spectral)

        spatial = self.spatial_conv(spatial)
        spatial = self.spatial_bn(spatial)
        spatial = self.spatial_act(spatial)
        spatial=self.spatial_se(spatial)
        if self.use_dropout:
            spatial = self.dropout(spatial)
        spatial = self.spatial_squeeze(spatial)

        return torch.cat((spectral, spatial), dim=1)


if __name__ == '__main__':
    x = torch.rand(2, 16, 640, 640)
    model = MixTitos(16, 16)
    x = model(x)
    print(x.shape)
