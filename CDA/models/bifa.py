# ---------------------------------------------------------------
# Copyright (c) 2021, NVIDIA Corporation. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# ---------------------------------------------------------------

from functools import partial
from models.seghead.segformer_head import SegFormerHead
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from mmseg.utils import get_root_logger
from mmcv.runner import load_checkpoint
import math
from models.bifa_help.ImplicitFunction import fpn_ifa
from models.backbone.my_transformer import *


class flowmlp(nn.Module):
    def __init__(self, inplane):
        super(flowmlp, self).__init__()
        self.dwconv = nn.Conv2d(inplane*4, inplane*4, 3, 1, 1, bias=True, groups=inplane)
        self.Conv_enlarge = nn.Conv2d(inplane, inplane*4, 1)
        self.Conv_shrink = nn.Conv2d(inplane*4, inplane, 1)
        self.gelu = nn.GELU()

    def forward(self, x):
        x = self.Conv_enlarge(x)
        x = self.dwconv(x)
        x = self.gelu(x)
        x = self.Conv_shrink(x)

        return x

class DiffFlowN(nn.Module):
    def __init__(self, inplane, h, w):
        """
        implementation of diffflow
        :param inplane:
        :param norm_layer:
        """
        super(DiffFlowN, self).__init__()
        self.flowmlp1 = flowmlp(inplane)
        self.flowmlp2 = flowmlp(inplane)
        self.flow_make1 = nn.Conv2d(inplane *2 , 2, kernel_size=3, padding=1, bias=False)

    def forward(self, x1, x2):

        x1 = self.flowmlp1(x1)
        x2 = self.flowmlp2(x2)

        size = x1.size()[2:]
        flow1 = self.flow_make1(torch.cat([x1, x2], dim=1))


        seg_flow_warp1 = self.flow_warp(x1, flow1, size) #A
        diff1 = torch.abs(seg_flow_warp1 - x2)

        return diff1

    def flow_warp(self, input, flow, size):
        out_h, out_w = size
        n, c, h, w = input.size()

        norm = torch.tensor([[[[out_w, out_h]]]]).type_as(input).to(input.device)
        # new
        h_grid = torch.linspace(-1.0, 1.0, out_h).view(-1, 1).repeat(1, out_w)
        w_gird = torch.linspace(-1.0, 1.0, out_w).repeat(out_h, 1)

        grid = torch.cat((w_gird.unsqueeze(2), h_grid.unsqueeze(2)), 2)
        grid = grid.repeat(n, 1, 1, 1).type_as(input).to(input.device)
        grid = grid + flow.permute(0, 2, 3, 1) / norm

        output = F.grid_sample(input, grid)
        return output


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        x = self.fc1(x)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., sr_ratio=1):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.cond = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.sigmoid = nn.Sigmoid()
        self.avgpool = nn.AvgPool2d(kernel_size=sr_ratio, stride=sr_ratio)
        self.avgpoolchannel = nn.AdaptiveAvgPool2d(1)


        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W, cond):
        B, N, C = x.shape
        q = self.q(x)
        q = q.reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)


        if self.sr_ratio > 1:
            x_ = x.permute(0, 2, 1).reshape(B, C, H, W)
            x_ = self.sr(x_)
            x_ = x_.reshape(B, C, -1).permute(0, 2, 1)
            x_ = self.norm(x_)
            kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        else:
            kv = self.kv(x).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        attn = (q @ k.transpose(-2, -1)) * self.scale

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x

class AttentionRealCrossChannel(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., sr_ratio=2):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.cond = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, H, W, cond):
        B, N, C = x.shape
        q = self.q(x)
        q = q.reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 3, 1)
        kv = self.kv(cond).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 4, 1)
        k, v = kv[0], kv[1]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).reshape(B, C, N).transpose(1, 2)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x


class Block(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, sr_ratio=1):
        super().__init__()
        self.sr_ratio = sr_ratio
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
            attn_drop=attn_drop, proj_drop=drop, sr_ratio=sr_ratio)
        self.attn_realchannel = AttentionRealCrossChannel(
            dim,
            num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
            attn_drop=attn_drop, proj_drop=drop, sr_ratio=sr_ratio)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.sigmoid = nn.Sigmoid()

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W, cond):
        x = x + self.drop_path(self.attn(self.norm1(x), H, W, cond))
        x = x + self.drop_path(self.attn_realchannel(self.norm1(x), H, W, self.norm1(cond)))
        x = x + self.drop_path(self.mlp(self.norm2(x), H, W)) #[B, N, C]

        return x

class OverlapPatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """

    def __init__(self, img_size=256, patch_size=7, stride=4, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)

        self.img_size = img_size
        self.patch_size = patch_size
        self.H, self.W = img_size[0] // patch_size[0], img_size[1] // patch_size[1]
        self.num_patches = self.H * self.W
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride,
                              padding=(patch_size[0] // 2, patch_size[1] // 2))
        self.norm = nn.LayerNorm(embed_dim)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        x = self.proj(x)
        _, _, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)

        return x, H, W


class MixVisionTransformer(nn.Module):
    def __init__(self, img_size=256, patch_size=16, in_chans=3, num_classes=1000, embed_dims=[64, 128, 256, 512],
                 num_heads=[1, 2, 4, 8], mlp_ratios=[4, 4, 4, 4], qkv_bias=False, qk_scale=None, drop_rate=0.,
                 attn_drop_rate=0., drop_path_rate=0., norm_layer=nn.LayerNorm,
                 depths=[3, 4, 6, 3], sr_ratios=[8, 4, 2, 1]):
        super().__init__()
        self.num_classes = num_classes
        self.depths = depths

        # patch_embed
        self.patch_embed1 = OverlapPatchEmbed(img_size=img_size, patch_size=7, stride=4, in_chans=in_chans,
                                              embed_dim=embed_dims[0])
        self.patch_embed2 = OverlapPatchEmbed(img_size=img_size // 4, patch_size=3, stride=2, in_chans=embed_dims[0],
                                              embed_dim=embed_dims[1])
        self.patch_embed3 = OverlapPatchEmbed(img_size=img_size // 8, patch_size=3, stride=2, in_chans=embed_dims[1],
                                              embed_dim=embed_dims[2])
        self.patch_embed4 = OverlapPatchEmbed(img_size=img_size // 16, patch_size=3, stride=2, in_chans=embed_dims[2],
                                              embed_dim=embed_dims[3])

        # transformer encoder
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule
        cur = 0
        self.block1 = nn.ModuleList([Block(
            dim=embed_dims[0], num_heads=num_heads[0], mlp_ratio=mlp_ratios[0], qkv_bias=qkv_bias, qk_scale=qk_scale,
            drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[cur + i], norm_layer=norm_layer,
            sr_ratio=sr_ratios[0])
            for i in range(depths[0])])
        self.norm1 = norm_layer(embed_dims[0])

        cur += depths[0]
        self.block2 = nn.ModuleList([Block(
            dim=embed_dims[1], num_heads=num_heads[1], mlp_ratio=mlp_ratios[1], qkv_bias=qkv_bias, qk_scale=qk_scale,
            drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[cur + i], norm_layer=norm_layer,
            sr_ratio=sr_ratios[1])
            for i in range(depths[1])])
        self.norm2 = norm_layer(embed_dims[1])

        cur += depths[1]
        self.block3 = nn.ModuleList([Block(
            dim=embed_dims[2], num_heads=num_heads[2], mlp_ratio=mlp_ratios[2], qkv_bias=qkv_bias, qk_scale=qk_scale,
            drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[cur + i], norm_layer=norm_layer,
            sr_ratio=sr_ratios[2])
            for i in range(depths[2])])
        self.norm3 = norm_layer(embed_dims[2])

        cur += depths[2]
        self.block4 = nn.ModuleList([Block(
            dim=embed_dims[3], num_heads=num_heads[3], mlp_ratio=mlp_ratios[3], qkv_bias=qkv_bias, qk_scale=qk_scale,
            drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[cur + i], norm_layer=norm_layer,
            sr_ratio=sr_ratios[3])
            for i in range(depths[3])])
        self.norm4 = norm_layer(embed_dims[3])

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def init_weights(self, pretrained=None):
        if isinstance(pretrained, str):
            logger = get_root_logger()
            load_checkpoint(self, pretrained, map_location='cpu', strict=False, logger=logger)

    def reset_drop_path(self, drop_path_rate):
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(self.depths))]
        cur = 0
        for i in range(self.depths[0]):
            self.block1[i].drop_path.drop_prob = dpr[cur + i]

        cur += self.depths[0]
        for i in range(self.depths[1]):
            self.block2[i].drop_path.drop_prob = dpr[cur + i]

        cur += self.depths[1]
        for i in range(self.depths[2]):
            self.block3[i].drop_path.drop_prob = dpr[cur + i]

        cur += self.depths[2]
        for i in range(self.depths[3]):
            self.block4[i].drop_path.drop_prob = dpr[cur + i]

    def freeze_patch_emb(self):
        self.patch_embed1.requires_grad = False

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed1', 'pos_embed2', 'pos_embed3', 'pos_embed4', 'cls_token'}  # has pos_embed may be better

    def get_classifier(self):
        return self.head

    def reset_classifier(self, num_classes, global_pool=''):
        self.num_classes = num_classes
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

    def forward_features1(self, x, cond):
        B = x.shape[0]

        # stage 1
        x, H, W = self.patch_embed1(x)
        cond, H, W = self.patch_embed1(cond)
        for i, blk in enumerate(self.block1):
            x = blk(x, H, W, cond)
        x = self.norm1(x)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        return x

    def forward_features2(self, x, cond):
        # stage 2
        B = x.shape[0]
        x, H, W = self.patch_embed2(x)
        cond, H, W = self.patch_embed2(cond)
        for i, blk in enumerate(self.block2):
            x = blk(x, H, W, cond)
        x = self.norm2(x)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        return x

    def forward_features3(self, x, cond):
        # stage 3
        B = x.shape[0]
        x, H, W = self.patch_embed3(x)
        cond, H, W = self.patch_embed3(cond)
        for i, blk in enumerate(self.block3):
            x = blk(x, H, W, cond)
        x = self.norm3(x)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        return x

    def forward_features4(self, x, cond):
        # stage 4
        B = x.shape[0]
        x, H, W = self.patch_embed4(x)
        cond, H, W = self.patch_embed4(cond)
        for i, blk in enumerate(self.block4):
            x = blk(x, H, W, cond)
        x = self.norm4(x)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

        return x

    def forward(self, x):
        x, outs = self.forward_features1(x)
        x, outs = self.forward_features2(x)
        x, outs = self.forward_features3(x)
        x, outs = self.forward_features4(x)

        return outs


class DWConv(nn.Module):
    def __init__(self, dim=768):
        super(DWConv, self).__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)

        return x

class mit_b0(MixVisionTransformer):
    def __init__(self, **kwargs):
        super(mit_b0, self).__init__(
            patch_size=4, embed_dims=[32, 64, 160, 256], num_heads=[1, 2, 5, 8], mlp_ratios=[4, 4, 4, 4],
            qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), depths=[2, 2, 2, 2], sr_ratios=[8, 4, 2, 1],
            drop_rate=0.0, drop_path_rate=0.1)

class BiFA(nn.Module):
    def __init__(self, backbone="mit_b5"):
        super().__init__()
        if backbone == "mit_b0":
            self.segformer = mit_b0()
            self.ckpt = torch.load(r"/home/lijingyi2021/CDA/experiments/pretrain/mit_b0.pth")
            self.segformer.load_state_dict(self.ckpt, False)
            self.head = SegFormerHead(in_channels=[32, 64, 160, 256],
                                      in_index=[0, 1, 2, 3],
                                      feature_strides=[4, 8, 16, 32],
                                      channels=128,
                                      dropout_ratio=0.1,
                                      num_classes=6,  # 64, 2
                                      align_corners=False,
                                      decoder_params=dict({"embed_dim": 768}))
        self.ckpt.pop("head.weight")
        self.ckpt.pop("head.bias")
        self.diffflow1 = DiffFlowN(inplane=32, h=64, w=64)
        self.diffflow2 = DiffFlowN(inplane=64, h=32, w=32)
        self.diffflow3 = DiffFlowN(inplane=160, h=16, w=16)
        self.diffflow4 = DiffFlowN(inplane=256, h=8, w=8)
        self.ifa = fpn_ifa(in_planes=256, ultra_pe=True, pos_dim=24, no_aspp=True, require_grad=True)
        
        # 添加图像级分类器组件
        # 特征转换层 - 将不同尺度特征转换为相同通道数
        self.cls_conv1 = nn.Conv2d(32, 64, kernel_size=1)
        self.cls_conv2 = nn.Conv2d(64, 64, kernel_size=1)
        self.cls_conv3 = nn.Conv2d(160, 64, kernel_size=1)
        self.cls_conv4 = nn.Conv2d(256, 64, kernel_size=1)
        
        # 全局池化层
        self.gap = nn.AdaptiveAvgPool2d(1)
        
        # 通道注意力模块
        self.channel_attention = nn.Sequential(
            nn.Conv2d(64*4, 64, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64*4, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, 5)  # 5种变化类型
        )

    def forward(self, x1, x2):
        diff_list = []
        cls_feats = []

        # stage 1
        x1_1 = self.segformer.forward_features1(x1, x2)
        x2_1 = self.segformer.forward_features1(x2, x1)
        diff0 = self.diffflow1(x1_1, x2_1)
        cls_feat1 = self.cls_conv1(diff0)
        cls_feats.append(self.gap(cls_feat1))

        # stage 2
        x1_2 = self.segformer.forward_features2(x1_1, x2_1)
        x2_2 = self.segformer.forward_features2(x2_1, x1_1)
        diff1 = self.diffflow2(x1_2, x2_2)
        cls_feat2 = self.cls_conv2(diff1)
        cls_feats.append(self.gap(cls_feat2))

        # stage 3
        x1_3 = self.segformer.forward_features3(x1_2, x2_2)
        x2_3 = self.segformer.forward_features3(x2_2, x1_2)
        diff2 = self.diffflow3(x1_3, x2_3)
        cls_feat3 = self.cls_conv3(diff2)
        cls_feats.append(self.gap(cls_feat3))

        # stage 4
        x1_4 = self.segformer.forward_features4(x1_3, x2_3)
        x2_4 = self.segformer.forward_features4(x2_3, x1_3)
        diff3 = torch.abs(x1_4 - x2_4)
        cls_feat4 = self.cls_conv4(diff3)
        cls_feats.append(self.gap(cls_feat4))

        diff_list.append(diff0)
        diff_list.append(diff1)
        diff_list.append(diff2)
        diff_list.append(diff3)

        # 像素级分割结果segmap_orign
        seg_pred = self.ifa(diff_list)

        # 图像级分类 - 多尺度特征融合
        # 拼接所有特征
        cls_feats_cat = torch.cat(cls_feats, dim=1)

        # 应用通道注意力
        channel_weights = self.channel_attention(cls_feats_cat)
        weighted_feats = cls_feats_cat * channel_weights

        # 分类
        cls_pred = self.classifier(weighted_feats)

        # 直接返回组合预测结果
        combined_pred = self.combine_predictions(seg_pred, cls_pred)

        return combined_pred

    def combine_predictions(self, seg_pred, cls_pred, threshold=0.5):
        """
        将像素级分割结果和图像级类别预测结合

        Args:
            seg_pred: 像素级分割预测 [B, C, H, W]
            cls_pred: 图像级类别预测 [B, 5]
            threshold: 分割掩码的阈值

        Returns:
            combined_pred: 结合后的预测结果 [B, C, H, W]，C为类别数量
        """
        batch_size = seg_pred.size(0)
        num_classes = 6  # 包括背景在内的类别总数
        height = seg_pred.size(2)
        width = seg_pred.size(3)

        # 获取分割预测中的变化区域 - 使用softmax而不是argmax保持梯度流
        if seg_pred.size(1) > 1:  # 多类别分割
            # 使用softmax获取概率
            seg_probs = F.softmax(seg_pred, dim=1)
            # 计算非背景类别的总概率作为变化区域
            change_mask = 1.0 - seg_probs[:, 0]  # 1 - 背景概率 = 变化区域概率
        else:  # 二值分割
            change_mask = torch.sigmoid(seg_pred[:, 0])

        # 获取图像级预测的类别概率
        cls_probs = F.softmax(cls_pred, dim=1)  # [B, 5]

        # 增加类别平衡因子，提高低频类别的权重
        # 根据训练日志，"消失"、"缩小"和"位移"类别的F1为0
        class_weights = torch.tensor([1.0, 2.5, 1.0, 2.5, 2.5],
                                     device=cls_pred.device)
        weighted_cls_probs = cls_probs * class_weights.unsqueeze(0)
        # 重新归一化
        weighted_cls_probs = weighted_cls_probs / (weighted_cls_probs.sum(dim=1, keepdim=True) + 1e-6)

        # 初始化组合预测结果 [B, C, H, W]
        combined_pred = torch.zeros((batch_size, num_classes, height, width), device=seg_pred.device)

        # 设置背景类别（索引0）
        combined_pred[:, 0] = 1.0 - change_mask

        # 对每个非背景类别
        for c in range(1, num_classes):
            # 修复：正确处理维度扩展
            if c <= weighted_cls_probs.size(1):
                # 获取当前类别的概率 [B]
                cls_prob = weighted_cls_probs[:, c - 1]
                # 将类别概率扩展为 [B, 1, 1] 然后广播到 [B, H, W]
                cls_prob_expanded = cls_prob.view(batch_size, 1, 1).expand(-1, height, width)

                # 使用分割特征增强类别预测
                # 对于不同类型的变化，使用不同的特征增强策略
                if c == 2:  # 消失类别
                    # 消失类别可能需要更强的特征对比
                    enhanced_mask = change_mask * (1.0 + 0.5 * torch.abs(seg_probs[:, 1] - seg_probs[:, 2]))
                    combined_pred[:, c] = enhanced_mask * cls_prob_expanded
                elif c == 4:  # 缩小类别
                    # 缩小类别与变大类别相反，可以利用这种关系
                    # 使用变大类别的反向特征
                    inverse_grow = 1.0 - seg_probs[:, 3]  # 假设索引3是变大类别
                    enhanced_mask = change_mask * inverse_grow
                    combined_pred[:, c] = enhanced_mask * cls_prob_expanded
                elif c == 5:  # 位移类别
                    # 位移类别需要考虑空间关系
                    # 使用边缘检测特征增强位移检测
                    edge_weight = torch.abs(
                        F.avg_pool2d(change_mask.unsqueeze(1), 3, stride=1, padding=1) - change_mask.unsqueeze(
                            1)).squeeze(1)
                    enhanced_mask = change_mask * (1.0 + edge_weight)
                    combined_pred[:, c] = enhanced_mask * cls_prob_expanded
                else:
                    # 其他类别使用原始方法
                    combined_pred[:, c] = change_mask * cls_prob_expanded

        return combined_pred






if __name__ == "__main__":
    img = torch.randn([8, 3, 256, 256]).to("cuda:0")
    gt = torch.randn([8, 256, 256]).to("cuda:0")
    seg = BiFA(backbone="mit_b0").to("cuda:0")

    res1  = seg(img, img)
    print("res shape is", res1.shape)


