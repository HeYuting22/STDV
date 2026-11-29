import torch
import os
import torch.nn as nn
from timm.models.layers import DropPath, Mlp
from lib.models.ostrack.utils import token2feature,feature2token
import torch.nn.functional as F
class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.kv1 = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.kv2 = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.downsample = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.event_weight_linear = nn.Linear(1, self.num_heads)

    def forward(self, rgb, event, modal, event_weight=None):
        B, N_old, C = rgb.shape
        H = W = int(N_old ** 0.5)

        if modal == 'rgb':
            rgb_down = rgb.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
            rgb_down = feature2token(self.downsample(rgb_down))
            B, N_new, C = rgb_down.shape
            kv = self.kv2(rgb_down).reshape(B, N_new, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            q = event.reshape(B, N_old, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
            k, v = kv[0], kv[1]
        else:
            event_down = event.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
            event_down = feature2token(self.downsample(event_down))
            B, N_new, C = event_down.shape
            kv = self.kv1(event_down).reshape(B, N_new, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            q = rgb.reshape(B, N_old, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
            k, v = kv[0], kv[1]

        attn = (q @ k.transpose(-2, -1)) * self.scale

        if event_weight is not None:
            attn_shape = attn.shape
            B_attn, H_attn, N_q, N_k = attn_shape
            if event_weight.dim() == 4 and event_weight.shape[1] == 1:
                H_q = int(N_q ** 0.5)
                H_k = int(N_k ** 0.5)
                event_weight = F.interpolate(event_weight, size=(H_q, H_k), mode='bilinear', align_corners=False)
                B_ev, C_ev, H_ev, W_ev = event_weight.shape
                event_weight = event_weight.permute(0, 2, 3, 1).reshape(-1, C_ev)
                event_weight = self.event_weight_linear(event_weight)
                event_weight = event_weight.view(B, H_q, H_k, self.num_heads).permute(0, 3, 1, 2)

                if H_q * H_k != N_k:
                    event_weight = event_weight.reshape(B, self.num_heads, -1)
                    pad = N_k - event_weight.shape[-1]
                    if pad > 0:
                        event_weight = F.pad(event_weight, (0, pad), value=1.0)
                    event_weight = event_weight[:, :, :N_k]
                    event_weight = event_weight.unsqueeze(2).expand(-1, -1, N_q, -1)
                else:
                    event_weight = event_weight.view(B, self.num_heads, N_k)
                    event_weight = event_weight.unsqueeze(2).expand(-1, -1, N_q, -1)


            if event_weight.shape != attn.shape:
                raise ValueError(f"event_weight.shape {event_weight.shape} != attn.shape {attn.shape}")
            attn = attn * event_weight

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N_old, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x


class Cross_Block(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.norm3 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, rgb, event, modal='rgb', event_weight=None):
        if modal == 'rgb':
            x = rgb
        else:
            x = event
        rgb_norm = self.norm1(rgb)
        event_norm = self.norm2(event)
        x = x + self.drop_path(self.attn(rgb_norm, event_norm, modal, event_weight=event_weight))
        x = x + self.mlp(self.norm3(x))
        return x
