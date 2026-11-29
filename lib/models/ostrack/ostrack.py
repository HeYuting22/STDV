
import torch.nn.functional as F
import math
import os
from typing import List

import torch
import cv2
from torch import nn
import numpy as np
from torch.nn.modules.transformer import _get_clones
from timm.models.vision_transformer import _cfg

from lib.models.layers.head import build_box_head
from lib.models.ostrack.vit import vit_base_patch16_224
from lib.models.ostrack.vit_ce import vit_large_patch16_224_ce, vit_base_patch16_224_ce
from lib.utils.box_ops import box_xyxy_to_cxcywh
from lib.models.ostrack.vit_ce import VisionTransformerCE
from lib.models.ostrack.vit import VisionTransformer
from lib.models.ostrack.utils import token2feature,feature2token
from lib.models.ostrack.poolingEvent import Eventpooling
from lib.models.ostrack.cross_model_attn import Cross_Block
from lib.models.ostrack.AdDeConv import DilatedConvNet

class OSTrack(nn.Module):
    def __init__(self, backbone, eventpooling, Cross_Block, transformer, box_head, aux_loss=False, head_type="CORNER"):
        super().__init__()
        self.backbone = backbone
        self.event_pooling = eventpooling
        self.cross_modal_attn = Cross_Block
        self.transfomer_block = transformer
        self.box_head = box_head
        self.aux_loss = aux_loss
        self.head_type = head_type
        if head_type == "CORNER" or head_type == "CENTER":
            self.feat_sz_s = int(box_head.feat_sz)
            self.feat_len_s = int(box_head.feat_sz ** 2)
            self.feat_len_s = int(box_head.feat_sz ** 2)
        if self.aux_loss:
            self.box_head = _get_clones(self.box_head, 6)
        self.dilatednet1 =  DilatedConvNet(in_channels=6, out_channels=1, num_layers=1)
        self.dilatednet3 =  DilatedConvNet(in_channels=30, out_channels=1, num_layers=3)
        self.dilatednet5 =  DilatedConvNet(in_channels=126, out_channels=1, num_layers=5)


    def forward(self, template: torch.Tensor,
                search: torch.Tensor,
                ce_template_mask=None,
                ce_keep_rate=None,
                return_last_attn=False
                ):
        z_rgb = template[:, :3, :, :]
        x_rgb = search[:, :3, :, :]
        z_event1 = template[:, 3:9, :, :]
        x_event1 = search[:, 3:9, :, :]
        z_event3 = template[:, 9:39, :, :]
        x_event3 = search[:, 9:39, :, :]
        z_event5 = template[:, 39:, :, :]
        x_event5 = search[:, 39:, :, :]
        z_event11 = self.dilatednet1(z_event1)
        x_event11 = self.dilatednet1(x_event1)
        z_event33 = self.dilatednet3(z_event3)
        x_event33 = self.dilatednet3(x_event3)
        z_event55 = self.dilatednet5(z_event5)
        x_event55 = self.dilatednet5(x_event5)

        event_stack_x = torch.cat([x_event11, x_event33, x_event55], dim=1)
        var_x = torch.var(event_stack_x, dim=1, keepdim=True)
        var_map_x = (var_x - var_x.min()) / (var_x.max() - var_x.min() + 1e-6)

        z_event = torch.cat([z_event11,z_event33, z_event55], dim=1)
        x_event = torch.cat([x_event11,x_event33, x_event55], dim=1)
        x_r, _ = self.backbone(z=z_rgb, x=x_rgb,
                                ce_template_mask=ce_template_mask,
                                ce_keep_rate=ce_keep_rate,
                                return_last_attn=return_last_attn, )
        z_rgb = x_r[:, :x_r.shape[1]-self.feat_len_s, :]
        x_rgb = x_r[:, -self.feat_len_s:, :]
        rgb = token2feature(x_rgb)
        x_event = self.event_pooling(x_event)
        z_event = self.event_pooling(z_event)
        event = x_event

        event2 = F.interpolate(var_map_x, size=(64, 16), mode='bilinear', align_corners=False)
        z_event = feature2token(z_event)
        x_event = feature2token(x_event)

        z_rgb = self.cross_modal_attn(z_rgb, z_event, 'rgb', event_weight=event2)
        z_event = self.cross_modal_attn(z_rgb, z_event, 'event', event_weight=event2)
        x_rgb = self.cross_modal_attn(x_rgb, x_event, 'rgb', event_weight=event2)
        x_event = self.cross_modal_attn(x_rgb, x_event, 'event', event_weight=event2)
        template = z_rgb + z_event
        search = x_rgb + x_event
        feat = token2feature(search)

        x, aux_dict = self.transfomer_block(z=template, x=search)
        feat_last = x
        if isinstance(x, list):
            feat_last = x[-1]
        out = self.forward_head(feat_last, rgb, event, None)
        out.update(aux_dict)
        out['backbone_feat'] = x
        return out

    def forward_head(self, cat_feature, x_rgb, x_event, gt_score_map=None):
        enc_opt = cat_feature[:, -self.feat_len_s:]
        opt = (enc_opt.unsqueeze(-1)).permute((0, 3, 2, 1)).contiguous()
        bs, Nq, C, HW = opt.size()
        opt_feat = opt.view(-1, C, self.feat_sz_s, self.feat_sz_s)
        opt_feat = opt_feat + x_rgb + x_event
        if self.head_type == "CORNER":

            pred_box, score_map = self.box_head(opt_feat, True)
            outputs_coord = box_xyxy_to_cxcywh(pred_box)
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            out = {'pred_boxes': outputs_coord_new,
                   'score_map': score_map,
                   }
            return out
        elif self.head_type == "CENTER":
            score_map_ctr, bbox, size_map, offset_map = self.box_head(opt_feat, gt_score_map)
            outputs_coord = bbox
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            out = {'pred_boxes': outputs_coord_new,
                   'score_map': score_map_ctr,
                   'size_map': size_map,
                   'offset_map': offset_map}
            return out
        else:
            raise NotImplementedError

def build_ostrack(cfg, training=True):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    pretrained_path = os.path.join(current_dir, 'pretrained_models')

    if cfg.MODEL.PRETRAIN_FILE and ('OSTrack' not in cfg.MODEL.PRETRAIN_FILE) and training:
        pretrained = os.path.join(pretrained_path, cfg.MODEL.PRETRAIN_FILE)
    else:
        pretrained = ''
    if cfg.MODEL.BACKBONE.TYPE == 'vit_base_patch16_224':
        backbone = vit_base_patch16_224(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE)
        hidden_dim = backbone.embed_dim
        patch_start_index = 1
    elif cfg.MODEL.BACKBONE.TYPE == 'vit_base_patch16_224_ce':
        backbone = vit_base_patch16_224_ce(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                           ce_loc=cfg.MODEL.BACKBONE.CE_LOC,
                                           ce_keep_ratio=cfg.MODEL.BACKBONE.CE_KEEP_RATIO,
                                           )
        event_backbone = event_pooling()
        cross_modal_attn = Cross_modal_attn()
        transformer_block = vit_base_embed_224(False)
        hidden_dim = backbone.embed_dim
        patch_start_index = 1
    elif cfg.MODEL.BACKBONE.TYPE == 'vit_large_patch16_224_ce':
        backbone = vit_large_patch16_224_ce(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                            ce_loc=cfg.MODEL.BACKBONE.CE_LOC,
                                            ce_keep_ratio=cfg.MODEL.BACKBONE.CE_KEEP_RATIO,
                                            )
        hidden_dim = backbone.embed_dim
        patch_start_index = 1
    else:
        raise NotImplementedError

    backbone.finetune_track(cfg=cfg, patch_start_index=patch_start_index)
    box_head = build_box_head(cfg, hidden_dim)
    model = OSTrack(
        backbone,
        event_backbone,
        cross_modal_attn,
        transformer_block,
        box_head,
        aux_loss=False,
        head_type=cfg.MODEL.HEAD.TYPE,
    )
    if 'OSTrack' in cfg.MODEL.PRETRAIN_FILE and training:
        checkpoint = torch.load(cfg.MODEL.PRETRAIN_FILE, map_location="cpu")
        missing_keys, unexpected_keys = model.load_state_dict(checkpoint["net"], strict=False)
        print('Load pretrained model from: ' + cfg.MODEL.PRETRAIN_FILE)
    return model

def _create_vision_transformerCE(pretrained=False, **kwargs):
    model = VisionTransformerCE(**kwargs)
    if pretrained:
        if 'npz' in pretrained:
            model.load_pretrained(pretrained, prefix='')
        else:
            checkpoint = torch.load(pretrained, map_location="cpu")

            missing_keys, unexpected_keys = model.load_state_dict(checkpoint["model"], strict=False)

            print('Load pretrained model from: ' + pretrained)
    return model

def event_pooling():
    model_kwargs = dict(
        embed_dims=[64, 256, 768],
        inplanes=9,
        downsamping=4,
        ca_num_heads=4,
        kernel=[3, 5, 7, 9],
        padding=[1, 2, 3, 4],
        stage=2
    )
    model = Eventpooling(**model_kwargs)
    return model

def _create_vision_transformer(pretrained=False, **kwargs):
    model = VisionTransformer(**kwargs)
    return model


def vit_base_embed_224(pretrained=False, **kwargs):

    model_kwargs = dict(
        patch_size=16, embed_dim=768, depth=4, num_heads=16, **kwargs)
    model = _create_vision_transformer(pretrained=pretrained, **model_kwargs)
    return model

def Cross_modal_attn():
    model = Cross_Block(dim=768, num_heads=16)
    return model
