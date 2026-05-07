import numbers

import torch
import torch.nn as nn
from torch.nn import init, Sequential
import numpy as np
import math
import torch.nn.functional as F
from einops import rearrange
from timm.models.layers import DropPath, to_2tuple, trunc_normal_

class Conv(nn.Module):
    # Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)
    default_act = nn.ReLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        return self.act(self.conv(x))

def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)

class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias

class LayerNorm1(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm1, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


def autopad(k, p=None):  # kernel, padding
    # Pad to 'same'
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p

class Conv(nn.Module):
    # Standard convolution
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):  # ch_in, ch_out, kernel, stride, padding, groups
        super(Conv, self).__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def fuseforward(self, x):
        return self.act(self.conv(x))

class Concat(nn.Module):
    # Concatenate a list of tensors along dimension
    def __init__(self, dimension=1):
        super(Concat, self).__init__()
        self.d = dimension

    def forward(self, x):
        # print(x.shape)
        return torch.cat(x, self.d)

class LearnableCoefficient(nn.Module):
    def __init__(self):
        super(LearnableCoefficient, self).__init__()
        self.bias = nn.Parameter(torch.FloatTensor([1.0]), requires_grad=True)

    def forward(self, x):
        out = x * self.bias
        return out
class LearnableWeights(nn.Module):
    def __init__(self):
        super(LearnableWeights, self).__init__()
        self.w1 = nn.Parameter(torch.tensor([0.5]), requires_grad=True)
        self.w2 = nn.Parameter(torch.tensor([0.5]), requires_grad=True)

    def forward(self, x1, x2):
        out = x1 * self.w1 + x2 * self.w2
        return out

class AdaptivePool2d(nn.Module):
    def __init__(self, output_h, output_w, pool_type='avg'):
        super(AdaptivePool2d, self).__init__()

        self.output_h = output_h
        self.output_w = output_w
        self.pool_type = pool_type

    def forward(self, x):
        bs, c, input_h, input_w = x.shape

        if (input_h > self.output_h) or (input_w > self.output_w):
            self.stride_h = input_h // self.output_h
            self.stride_w = input_w // self.output_w
            self.kernel_size = (input_h - (self.output_h - 1) * self.stride_h, input_w - (self.output_w - 1) * self.stride_w)

            if self.pool_type == 'avg':
                y = nn.AvgPool2d(kernel_size=self.kernel_size, stride=(self.stride_h, self.stride_w), padding=0)(x)
            else:
                y = nn.MaxPool2d(kernel_size=self.kernel_size, stride=(self.stride_h, self.stride_w), padding=0)(x)
        else:
            y = x

        return y

class CrossAttention(nn.Module):
    def __init__(self, d_model, d_k, d_v, h, attn_pdrop=.1, resid_pdrop=.1):
        '''
        :param d_model: Output dimensionality of the model
        :param d_k: Dimensionality of queries and keys
        :param d_v: Dimensionality of values
        :param h: Number of heads
        '''
        super(CrossAttention, self).__init__()
        assert d_k % h == 0
        self.d_model = d_model
        self.d_k = d_model // h
        self.d_v = d_model // h
        self.h = h

        # key, query, value projections for all heads
        self.que_proj_spectral = Conv(d_model, d_model, k=1, s=1, p=0)
        self.key_proj_spectral = Conv(d_model, d_model, k=1, s=1, p=0)
        self.val_proj_spectral = Conv(d_model, d_model, k=1, s=1, p=0)

        self.que_proj_spatial = Conv(d_model, d_model, k=1, s=1, p=0)
        self.key_proj_spatial = Conv(d_model, d_model, k=1, s=1, p=0)
        self.val_proj_spatial = Conv(d_model, d_model, k=1, s=1, p=0)

        self.out_proj_spectral = Conv(h * self.d_v, d_model, k=1, s=1, p=0)  # output projection
        self.out_proj_spatial = Conv(h * self.d_v, d_model, k=1, s=1, p=0)  # output projection

        # regularization
        self.attn_drop = nn.Dropout(attn_pdrop)
        self.resid_drop = nn.Dropout(resid_pdrop)

        # layer norm
        self.LN1 = LayerNorm1(d_model, 'WithBias')
        self.LN2 = LayerNorm1(d_model, 'WithBias')

        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, x, attention_mask=None, attention_weights=None):
        '''
        Computes Self-Attention
        Args:
            x (tensor): input (token) dim:(b_s, nx, c),
                b_s means batch size
                nx means length, for CNN, equals H*W, i.e. the length of feature maps
                c means channel, i.e. the channel of feature maps
            attention_mask: Mask over attention values (b_s, h, nq, nk). True indicates masking.
            attention_weights: Multiplicative weights for attention values (b_s, h, nq, nk).
        Return:
            output (tensor): dim:(b_s, nx, c)
        '''
        spectral_fea = x[0]
        spatial_fea = x[1]
        b, c, h, w= spectral_fea.shape

        # Self-Attention
        spectral_fea = self.LN1(spectral_fea)
        q_spectral = self.que_proj_spectral(spectral_fea).contiguous().view(b, self.h, self.d_k, h*w).permute(0, 1, 3, 2)  # (b_s, h, nq, d_k) (B, head, h*w, c)
        k_spectral = self.key_proj_spectral(spectral_fea).contiguous().view(b, self.h, self.d_k, h*w).permute(0, 1, 3, 2)  # (b_s, h, d_k, nk) K^T(B, head, h*w, c)
        v_spectral = self.val_proj_spectral(spectral_fea).contiguous().view(b, self.h, self.d_v, h*w).permute(0, 1, 2, 3)  # (b_s, h, nk, d_v) (B, head, c, h*w)

        spatial_fea = self.LN2(spatial_fea)
        q_spatial = self.que_proj_spatial(spatial_fea).contiguous().view(b, self.h, self.d_k, h*w).permute(0, 1, 2, 3)  # (b_s, h, nq, d_k) (B, head, c, h*w)
        k_spatial = self.key_proj_spatial(spatial_fea).contiguous().view(b, self.h, self.d_k, h*w).permute(0, 1, 2, 3)  # (b_s, h, d_k, nk) K^T (B, head, c, h*w)
        v_spatial = self.val_proj_spatial(spatial_fea).contiguous().view(b, self.h, self.d_v, h*w).permute(0, 1, 3, 2)  # (b_s, h, nk, d_v) (B, head, h*w, c)

        att_spectral = torch.matmul(q_spatial, k_spectral) / np.sqrt(self.d_k)
        att_spatial = torch.matmul(q_spectral, k_spatial) / np.sqrt(self.d_k)
        # att_vis = torch.matmul(k_vis, q_ir) / np.sqrt(self.d_k)
        # att_ir = torch.matmul(k_ir, q_vis) / np.sqrt(self.d_k)

        # get attention matrix
        att_spectral = torch.softmax(att_spectral, -1)
        att_spectral = self.attn_drop(att_spectral)
        att_spatial = torch.softmax(att_spatial, -1)
        att_spatial = self.attn_drop(att_spatial)

        # output
        out_spectral = torch.matmul(att_spectral, v_spectral).view(b, self.h*self.d_v, h, w)  # (b, c, h, w)
        out_spectral = self.resid_drop(self.out_proj_spectral(out_spectral)) # (b_s, nq, d_model)
        out_spatial = torch.matmul(att_spatial, v_spatial).permute(0, 1, 3, 2).contiguous().view(b, self.h*self.d_v, h, w)  # (b, c, h, w)
        out_spatial = self.resid_drop(self.out_proj_spatial(out_spatial)) # (b_s, nq, d_model)

        return [out_spectral, out_spatial]

class MSSETMlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.conv1 = Conv(in_features, hidden_features, 1, 1)
        self.act = act_layer()
        self.conv2 = Conv(hidden_features, out_features, 1, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.conv1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.conv2(x)
        x = self.drop(x)
        return x

## Gated-Dconv Feed-Forward Network(GDFN)
class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=2.66, bias=False):
        super(FeedForward, self).__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.project_in = Conv(dim, hidden_features * 2, k=1, p=0)
        self.dwconv = Conv(hidden_features * 2, hidden_features * 2, k=3, s=1, p=1, g=hidden_features * 2)
        self.project_out = Conv(hidden_features, dim, k=1)
    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x

class CrossTransformerBlock(nn.Module):
    def __init__(self, d_model, d_k, d_v, h, block_exp, attn_pdrop, resid_pdrop):
        """
        :param d_model: Output dimensionality of the model
        :param d_k: Dimensionality of queries and keys
        :param d_v: Dimensionality of values
        :param h: Number of heads
        :param block_exp: Expansion factor for MLP (feed foreword network)
        """
        super(CrossTransformerBlock, self).__init__()
        self.ln_input = nn.LayerNorm(d_model)
        self.ln_output = nn.LayerNorm(d_model)
        self.crossatt = CrossAttention(d_model, d_k, d_v, h, attn_pdrop, resid_pdrop)
        self.mlp_spectral = MSSETMlp(d_model, hidden_features=d_model*4)
        self.mlp_spatial = MSSETMlp(d_model, hidden_features=d_model*4)
        # self.mlp_spectral = FeedForward(d_model)
        # self.mlp_spatial = FeedForward(d_model)

        # Layer norm
        self.LN1 = LayerNorm1(d_model, 'WithBias')
        self.LN2 = LayerNorm1(d_model, 'WithBias')

        # Learnable Coefficient
        self.coefficient1 = LearnableCoefficient()
        self.coefficient2 = LearnableCoefficient()
        self.coefficient3 = LearnableCoefficient()
        self.coefficient4 = LearnableCoefficient()
        self.coefficient5 = LearnableCoefficient()
        self.coefficient6 = LearnableCoefficient()
        self.coefficient7 = LearnableCoefficient()
        self.coefficient8 = LearnableCoefficient()

    def forward(self, x):
        spectral_fea = x[0]
        spatial_fea = x[1]
        assert spectral_fea.shape[0] == spatial_fea.shape[0]
        b, c, h, w = spectral_fea.size()

        # with Learnable Coefficient
        spectral_fea_out, spatial_fea_out = self.crossatt([spectral_fea, spatial_fea])
        spectral_att_out = self.coefficient1(spectral_fea) + self.coefficient2(spectral_fea_out)
        spatial_att_out = self.coefficient3(spatial_fea) + self.coefficient4(spatial_fea_out)
        spectral_fea_flat = self.coefficient5(spectral_att_out) + self.coefficient6(self.mlp_spectral(self.LN2(spectral_att_out)))
        spatial_fea_flat = self.coefficient7(spatial_att_out) + self.coefficient8(self.mlp_spatial(self.LN2(spatial_att_out)))

        return [spectral_fea_flat, spatial_fea_flat]

class TransformerFusionBlockDual_CSS_MultiConv(nn.Module):
    def __init__(self, d_model, vert_anchors=16, horz_anchors=16, h=8, block_exp=4, n_layer=1, embd_pdrop=0.1,
                 attn_pdrop=0.1, resid_pdrop=0.1):
        super(TransformerFusionBlockDual_CSS_MultiConv, self).__init__()

        self.n_embd = d_model
        self.vert_anchors = vert_anchors
        self.horz_anchors = horz_anchors
        d_k = d_model
        d_v = d_model
        self.patch_embed_spectral = PatchEmbed(in_chans=d_model)
        self.patch_embed_spatial = PatchEmbed(in_chans=d_model)

        # positional embedding parameter (learnable), rgb_fea + ir_fea
        self.pos_emb_spectral = nn.Parameter(torch.zeros(1, self.n_embd, vert_anchors, horz_anchors))
        self.pos_emb_spatial = nn.Parameter(torch.zeros(1, self.n_embd, vert_anchors, horz_anchors))

        # downsampling
        # self.avgpool = nn.AdaptiveAvgPool2d((self.vert_anchors, self.horz_anchors))
        # self.maxpool = nn.AdaptiveMaxPool2d((self.vert_anchors, self.horz_anchors))

        self.avgpool = AdaptivePool2d(self.vert_anchors, self.horz_anchors, 'avg')
        self.maxpool = AdaptivePool2d(self.vert_anchors, self.horz_anchors, 'max')

        # LearnableCoefficient
        self.spectral_coefficient = LearnableWeights()
        self.spatial_coefficient = LearnableWeights()

        # init weights
        self.apply(self._init_weights)

        # cross transformer
        self.crosstransformer = nn.Sequential(
            *[CrossTransformerBlock(d_model, d_k, d_v, h, block_exp, attn_pdrop, resid_pdrop) for layer in
              range(n_layer)])

        # Concat
        self.concat = Concat(dimension=1)

        # conv1x1
        self.conv1x1_out = Conv(c1=d_model * 2, c2=d_model, k=1, s=1, p=0, g=1, act=True)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(self, x):
        spectral_fea = x[0]
        spatial_fea = x[1]
        assert spectral_fea.shape[0] == spatial_fea.shape[0]
        bs, c, h, w = spectral_fea.shape

        # ------------------------- cross-modal feature fusion -----------------------#
        # new_rgb_fea = (self.avgpool(rgb_fea) + self.maxpool(rgb_fea)) / 2
        new_spectral_fea = self.spectral_coefficient(self.avgpool(spectral_fea), self.maxpool(spectral_fea))
        new_c, new_h, new_w = new_spectral_fea.shape[1], new_spectral_fea.shape[2], new_spectral_fea.shape[3]
        new_spectral_fea = self.patch_embed_spectral(new_spectral_fea)
        new_spectral_fea = new_spectral_fea + self.pos_emb_spectral

        # new_ir_fea = (self.avgpool(ir_fea) + self.maxpool(ir_fea)) / 2
        new_spatial_fea = self.spatial_coefficient(self.avgpool(spatial_fea), self.maxpool(spatial_fea))
        new_spatial_fea = self.patch_embed_spatial(new_spatial_fea)
        new_spatial_fea = new_spatial_fea +self.pos_emb_spatial
        spectral_fea_flat, spatial_fea_flat = self.crosstransformer([new_spectral_fea, new_spatial_fea])

        spectral_fea_CFE = spectral_fea_flat.contiguous().view(bs, new_h, new_w, new_c).permute(0, 3, 1, 2)
        if self.training == True:
            spectral_fea_CFE = F.interpolate(spectral_fea_CFE, size=([h, w]), mode='nearest')
        else:
            spectral_fea_CFE = F.interpolate(spectral_fea_CFE, size=([h, w]), mode='bilinear')
        # new_spectral_fea = spectral_fea_CFE + spectral_fea
        spatial_fea_CFE = spatial_fea_flat.contiguous().view(bs, new_h, new_w, new_c).permute(0, 3, 1, 2)
        if self.training == True:
            spatial_fea_CFE = F.interpolate(spatial_fea_CFE, size=([h, w]), mode='nearest')
        else:
            spatial_fea_CFE = F.interpolate(spatial_fea_CFE, size=([h, w]), mode='bilinear')
        # new_spatial_fea = spatial_fea_CFE + spatial_fea

        # new_fea = self.concat([new_spectral_fea, new_spatial_fea])
        # new_fea = self.conv1x1_out(new_fea)
        return spectral_fea_CFE, spatial_fea_CFE

class PatchEmbed(nn.Module):
    def __init__(self, patch_size=[1, 3, 5, 7], in_chans=16):
        super().__init__()
        patch_size = to_2tuple(patch_size)
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.hidden_dim = in_chans // 4
        self.projs = nn.ModuleList()
        for i, ps in enumerate(patch_size):
            stride = 1
            padding = i
            self.projs.append(
                nn.Sequential(
                    Conv(self.in_chans, self.hidden_dim, k=1, s=1, p=0),
                    Conv(self.hidden_dim, self.hidden_dim, k=ps, s=stride, p=padding, g=self.hidden_dim),
                )
            )

    def forward(self, x):
        xs = []
        for i in range(len(self.projs)):
            tx = self.projs[i](x)
            xs.append(tx)  # B Ph*Pw C
        x = torch.cat(xs, dim=1)
        return x


if __name__ == '__main__':
    model = TransformerFusionBlockDual_CSS_MultiConv(16, 8, 8)
    device = torch.device("cuda:0")
    model = model.to(device)
    model.eval()
    # 模拟输入数据
    rgb_input = torch.randn((1, 16, 640, 640)).to(device)
    ir_input = torch.randn((1, 16, 640, 640)).to(device)
    x, y = model([rgb_input, ir_input])
    print(y.shape)