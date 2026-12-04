"""Shared video encoder (VideoMAE) + separate verb (97) and noun (300) heads."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_MODEL = "MCG-NJU/videomae-base-finetuned-kinetics"


class AttnPool(nn.Module):
    """Attention pooling: ONE learned query attends over all video tokens (multi-head).

    Output is a residual correction that starts at exactly zero (proj is zero-initialised),
    so at step 0 the model is identical to the mean-pooling baseline and can only learn to improve."""

    def __init__(self, dim, heads=8):
        super().__init__()
        assert dim % heads == 0
        self.h = heads
        self.norm = nn.LayerNorm(dim)
        self.q = nn.Parameter(torch.randn(1, heads, 1, dim // heads) * 0.02)
        self.kv = nn.Linear(dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, tokens):  # (B, N, D) -> (B, D)
        B, N, D = tokens.shape
        k, v = self.kv(self.norm(tokens)).chunk(2, dim=-1)
        k = k.view(B, N, self.h, D // self.h).transpose(1, 2)  # (B, heads, N, d)
        v = v.view(B, N, self.h, D // self.h).transpose(1, 2)
        o = F.scaled_dot_product_attention(self.q.expand(B, -1, -1, -1).to(k.dtype), k, v)  # (B, heads, 1, d)
        return self.proj(o.transpose(1, 2).reshape(B, D))


class VideoMAEVerbNoun(nn.Module):
    """name='tiny-random' builds a very small randomly initialised model (no download),
    only meant for smoke-testing the pipeline."""

    def __init__(self, name=DEFAULT_MODEL, num_frames=16, n_verb=97, n_noun=300,
                 dropout=0.1, freeze_backbone=False, grad_ckpt=False,
                 head="linear", attn_heads=8):
        super().__init__()
        self.head_type = head
        from transformers import VideoMAEConfig, VideoMAEForVideoClassification

        if name == "tiny-random":
            cfg = VideoMAEConfig(image_size=224, patch_size=32, num_frames=num_frames,
                                 tubelet_size=2, hidden_size=64, num_hidden_layers=2,
                                 num_attention_heads=2, intermediate_size=128,
                                 use_mean_pooling=True)
            full = VideoMAEForVideoClassification(cfg)
        else:
            # num_frames can differ from 16: VideoMAE uses fixed sinusoidal position embeddings
            full = VideoMAEForVideoClassification.from_pretrained(name, num_frames=num_frames)
        self.backbone = full.videomae
        self.fc_norm = full.fc_norm  # None when the checkpoint uses CLS pooling
        hidden = full.config.hidden_size
        del full  # drops the original 400-class Kinetics head

        if grad_ckpt:
            self.backbone.gradient_checkpointing_enable()
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.drop = nn.Dropout(dropout)
        self.verb_head = nn.Linear(hidden, n_verb)
        self.noun_head = nn.Linear(hidden, n_noun)
        for h in (self.verb_head, self.noun_head):
            nn.init.normal_(h.weight, std=0.02)
            nn.init.zeros_(h.bias)
        if head == "attn":  # each task gets its own attention pool over the tokens
            self.verb_pool = AttnPool(hidden, attn_heads)
            self.noun_pool = AttnPool(hidden, attn_heads)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, 3, H, W) normalised -> (B, hidden). Reusable by other tasks (e.g. STA)."""
        h = self.backbone(pixel_values=x).last_hidden_state
        return self.fc_norm(h.mean(1)) if self.fc_norm is not None else h[:, 0]

    def forward(self, x: torch.Tensor):
        if self.head_type == "attn":
            h = self.backbone(pixel_values=x).last_hidden_state
            base = self.fc_norm(h.mean(1)) if self.fc_norm is not None else h[:, 0]
            fv = self.drop(base + self.verb_pool(h))
            fn = self.drop(base + self.noun_pool(h))
            return self.verb_head(fv), self.noun_head(fn)
        f = self.drop(self.features(x))
        return self.verb_head(f), self.noun_head(f)

    def backbone_params(self):
        ps = list(self.backbone.parameters())
        if self.fc_norm is not None:
            ps += list(self.fc_norm.parameters())
        return ps

    def head_params(self):
        ps = list(self.verb_head.parameters()) + list(self.noun_head.parameters())
        if self.head_type == "attn":
            ps += list(self.verb_pool.parameters()) + list(self.noun_pool.parameters())
        return ps
