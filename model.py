from __future__ import print_function
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import StepLR
import torchvision.models as models
import timm
from pprint import pprint
import numpy as np
from tqdm import tqdm
from torch.utils.data.sampler import BatchSampler
from gradient_reversal.module import GradientReversal
from pooling import AttentionPool
from quality_maps import weighted_pool


def load_checkpoint_flexible(model, checkpoint_path, map_location="cpu"):
    """Load state_dict with strict=False and log missing/unexpected keys."""
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    missing, unexpected = model.load_state_dict(checkpoint, strict=False)
    print(f"[load_checkpoint] path={checkpoint_path}")
    print(f"[load_checkpoint] missing keys ({len(missing)}): {missing}")
    print(f"[load_checkpoint] unexpected keys ({len(unexpected)}): {unexpected}")
    return missing, unexpected


def vit_token_sequence(vit, image):
    """
    Return full ViT token sequence [B, T, D] (CLS + patches), not pooled CLS.

    timm's vit.forward / forward_features often returns only [B, D] (CLS).
    Stage-2 fusion needs the full sequence (T=197 for patch16 224).
    """
    x = vit.patch_embed(image)
    # Old timm (0.5): patch_embed -> [B, T, D]; newer may return NCHW
    if x.ndim == 4:
        x = x.flatten(2).transpose(1, 2)

    if getattr(vit, "cls_token", None) is not None:
        cls = vit.cls_token.expand(x.shape[0], -1, -1)
        if getattr(vit, "dist_token", None) is not None:
            x = torch.cat((cls, vit.dist_token.expand(x.shape[0], -1, -1), x), dim=1)
        else:
            x = torch.cat((cls, x), dim=1)

    if hasattr(vit, "_pos_embed"):
        x = vit._pos_embed(x)
    elif getattr(vit, "pos_embed", None) is not None:
        x = x + vit.pos_embed
        x = vit.pos_drop(x) if hasattr(vit, "pos_drop") else x
    else:
        if hasattr(vit, "pos_drop"):
            x = vit.pos_drop(x)

    if hasattr(vit, "patch_drop"):
        x = vit.patch_drop(x)
    if hasattr(vit, "norm_pre"):
        x = vit.norm_pre(x)

    x = vit.blocks(x)
    x = vit.norm(x)

    if x.ndim != 3:
        raise RuntimeError(
            f"vit_token_sequence expected [B,T,D], got shape {tuple(x.shape)}. "
            "Check timm version (project expects timm 0.5.0 wheel)."
        )
    return x


class SwinModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.swin_cl = timm.create_model('vit_large_patch16_224_in21k', pretrained=True, num_classes=0)
        self.swin_cb = self.swin_cl
        
        self.linear_cl = nn.Sequential(nn.Linear(1024, 1024),
                                       nn.ReLU(),
                                       nn.Linear(1024, 1024))
        self.linear_cb = nn.Linear(1024, 1024)

    def freeze_encoder(self):
        for param in self.swin_cl.parameters():
            param.requires_grad = False
        for param in self.swin_cb.parameters():
            param.requires_grad = False

    def unfreeze_encoder(self):
        for param in self.swin_cl.parameters():
            param.requires_grad = True
        for param in self.swin_cb.parameters():
            param.requires_grad = True

    def get_embeddings(self, image, ftype):
        linear = self.linear_cl if ftype == "contactless" else self.linear_cl
        swin   = self.swin_cl   if ftype == "contactless" else self.swin_cb
        
        tokens = swin(image)
        emb_mean = tokens.mean(dim=1)
        feat = linear(emb_mean)
        tokens_transformed = linear(tokens)
        return feat, tokens

    def forward(self, x_cl, x_cb):
        x_cl_tokens = self.swin_cl(x_cl)
        x_cb_tokens = self.swin_cb(x_cb)

        x_cl_mean = x_cl_tokens.mean(dim=1)
        x_cb_mean = x_cb_tokens.mean(dim=1)

        x_cl = self.linear_cl(x_cl_mean)
        x_cl_tokens_transformed = self.linear_cl(x_cl_tokens)

        x_cb = self.linear_cl(x_cb_mean)
        x_cb_tokens_transformed = self.linear_cl(x_cb_tokens)

        return x_cl, x_cb, x_cl_tokens, x_cb_tokens

class SwinModel_domain_agnostic(nn.Module):
    def __init__(self):
        super().__init__()
        self.swin_cl = timm.create_model('vit_large_patch16_224_in21k', pretrained=True, num_classes=0)
        self.swin_cb = self.swin_cl #timm.create_model('vit_large_patch16_224_in21k', pretrained=True, num_classes=0)
        
        self.linear_cl = nn.Sequential(nn.Linear(1024, 1024),
                                       nn.ReLU(),
                                       nn.Linear(1024, 1024))
        self.linear_cb = nn.Linear(1024, 1024)
        self.classify = nn.Sequential(GradientReversal(alpha=0.6),  # original 0.8
                                      nn.Linear(1024,512),
                                      nn.ReLU(),
                                      nn.Linear(512,8))

    def freeze_encoder(self):
        for param in self.swin_cl.parameters():
            param.requires_grad = False
        for param in self.swin_cb.parameters():
            param.requires_grad = False

    def unfreeze_encoder(self):
        for param in self.swin_cl.parameters():
            param.requires_grad = True
        for param in self.swin_cb.parameters():
            param.requires_grad = True

    def get_embeddings(self, image, ftype):
        linear = self.linear_cl if ftype == "contactless" else self.linear_cl
        swin   = self.swin_cl   if ftype == "contactless" else self.swin_cb
        
        tokens = swin(image)
        emb_mean = tokens.mean(dim=1)
        feat = linear(emb_mean)
        tokens_transformed = linear(tokens)
        return feat, tokens

    def forward(self, x_cl, x_cb):
        x_cl_tokens = self.swin_cl(x_cl)
        x_cb_tokens = self.swin_cb(x_cb)

        x_cl_mean = x_cl_tokens.mean(dim=1)
        x_cb_mean = x_cb_tokens.mean(dim=1)

        x_cl = self.linear_cl(x_cl_mean)
        x_cl_tokens_transformed = self.linear_cl(x_cl_tokens)

        x_cb = self.linear_cl(x_cb_mean)
        x_cb_tokens_transformed = self.linear_cl(x_cb_tokens)

        domain_class_cl = self.classify(x_cl_mean)
        domain_class_cb = self.classify(x_cb_mean)

        return x_cl, x_cb, x_cl_tokens, x_cb_tokens, domain_class_cl, domain_class_cb

class SwinModel_Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_dim        = 1024
        self.swin_cl            = timm.create_model('vit_large_patch16_224_in21k', pretrained=True, num_classes=0)  
        self.encoder_layer      = nn.TransformerEncoderLayer(d_model=self.feature_dim, nhead=4, dropout=0.5, batch_first=True, norm_first=True, activation="gelu")
        self.fusion             = nn.TransformerEncoder(self.encoder_layer, num_layers=2)
        self.sep_token          = nn.Parameter(torch.randn(1, 1, self.feature_dim))
        self.output_logit_mlp   = nn.Sequential(nn.Linear(1024, 512),
                                       nn.ReLU(),
                                       nn.Dropout(),
                                       nn.Linear(512, 1))
        self.linear_cl          = nn.Sequential(nn.Linear(1024, 1024),
                                       nn.ReLU(),
                                       nn.Linear(1024, 1024))
        # Replaces equal mean() after fusion — shared for both fingerprint halves
        self.attention_pool     = AttentionPool(self.feature_dim)
        # "mean" = BASE; "attention" = learned A; "gabor" = quality-guided B
        self.pooling_mode       = "attention"

    def set_pooling_mode(self, mode: str):
        mode = mode.lower().strip()
        if mode not in ("mean", "attention", "gabor"):
            raise ValueError(
                f"pooling_mode must be 'mean', 'attention' or 'gabor', got {mode!r}"
            )
        self.pooling_mode = mode
        print(f"[SwinModel_Fusion] pooling_mode={self.pooling_mode}")

    def load_pretrained_models(self, swin_cl_path, fusion_ckpt_path):
        swin_cl_state_dict = torch.load(swin_cl_path)
        new_dict = {}
        for key in swin_cl_state_dict.keys():
            if "swin_cl" in key:
                new_dict[key.replace("swin_cl.","")] = swin_cl_state_dict[key] 
        self.swin_cl.load_state_dict(new_dict)

        fusion_params = torch.load(fusion_ckpt_path)
        new_dict = {}
        for key in fusion_params.keys():
            if "encoder_layer" in key:
                new_dict[key.replace("encoder_layer.","")] = fusion_params[key] 
        self.encoder_layer.load_state_dict(new_dict)
        
        new_dict = {}
        for key in fusion_params.keys():
            if "fusion" in key:
                new_dict[key.replace("fusion.","")] = fusion_params[key] 
        self.fusion.load_state_dict(new_dict)
        
        self.sep_token = nn.Parameter(fusion_params["sep_token"])   

        new_dict = {}
        for key in fusion_params.keys():
            if "output_logit_mlp" in key:
                new_dict[key.replace("output_logit_mlp.","")] = fusion_params[key] 
        self.output_logit_mlp.load_state_dict(new_dict)

    def l2_norm(self,input):
        input_size = input.shape[0]
        buffer     = torch.pow(input, 2)
        normp      = torch.sum(buffer, 1).add_(1e-12)
        norm       = torch.sqrt(normp)
        _output    = torch.div(input, norm.view(-1, 1).expand_as(input))
        return _output

    def combine_features(
        self,
        fingerprint_1_tokens,
        fingerprint_2_tokens,
        weights_1=None,
        weights_2=None,
    ):
        # Pair of token sequences -> similarities, distances
        batch_size                  = fingerprint_1_tokens.shape[0]
        sep_token                   = self.sep_token.repeat(batch_size, 1, 1)
        combine_features            = torch.cat((fingerprint_1_tokens, sep_token, fingerprint_2_tokens), dim=1)
        fused_match_representation  = self.fusion(combine_features)
        tok_1 = fused_match_representation[:, :197, :]
        tok_2 = fused_match_representation[:, 198:, :]
        if self.pooling_mode == "mean":
            # Original Ridgeformer Stage-2 BASE
            fingerprint_1 = tok_1.mean(dim=1)
            fingerprint_2 = tok_2.mean(dim=1)
        elif self.pooling_mode == "gabor":
            if weights_1 is None or weights_2 is None:
                raise RuntimeError("pooling_mode=gabor requires Gabor weights for both fingerprints")
            fingerprint_1 = weighted_pool(tok_1, weights_1.to(tok_1.device))
            fingerprint_2 = weighted_pool(tok_2, weights_2.to(tok_2.device))
        else:
            fingerprint_1, _ = self.attention_pool(tok_1)
            fingerprint_2, _ = self.attention_pool(tok_2)

        fingerprint_1_norm = self.l2_norm(fingerprint_1)
        fingerprint_2_norm = self.l2_norm(fingerprint_2)

        similarities = torch.sum(fingerprint_1_norm * fingerprint_2_norm, axis=1)

        differences  = fingerprint_1 - fingerprint_2
        squared_differences = differences ** 2
        sum_squared_differences = torch.sum(squared_differences, axis=1)
        distances = torch.sqrt(sum_squared_differences)
        return similarities, distances
    
    def get_tokens(self, image, ftype):
        return vit_token_sequence(self.swin_cl, image)

    def freeze_backbone(self):
        for param in self.swin_cl.parameters():
            param.requires_grad = False

    def freeze_for_attn_pooling(self):
        """Freeze everything except AttentionPool (ViT, fusion, SEP, ...)."""
        for name, param in self.named_parameters():
            param.requires_grad = name.startswith("attention_pool")

    def forward(self, x_cl, x_cb):
        x_cl_tokens = vit_token_sequence(self.swin_cl, x_cl)
        x_cb_tokens = vit_token_sequence(self.swin_cl, x_cb)
        return x_cl_tokens, x_cb_tokens
