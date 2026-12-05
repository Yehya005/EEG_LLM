"""DiffEEG V1 / V2 backbones as feature encoders.

The embedding is what every DiffEEG downstream script computes: the CLEAN window is fed to
the encoder once per probe timestep (the timestep acts only through FiLM conditioning; no
noise is added), each of the 4 encoder levels is average-pooled over time, and everything
is concatenated. V1: 5 x 480 = 2,400 dims. V2: 5 x 960 = 4,800 dims. The bottleneck and
decoder are never run.
"""
from __future__ import annotations

import importlib.util

import torch
import torch.nn as nn

import config as C


def _import(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_backbone(name, device, pretrained=True):
    cfg = C.BACKBONES[name]
    mod = _import(cfg["code"], f"_diffeeg_{name}")
    bb = mod.DeepEnhancedEEGDiffusionModel(**cfg["arch"])
    if pretrained:
        ck = torch.load(cfg["ckpt"], map_location="cpu", weights_only=False)
        bb.load_state_dict(ck["model_state_dict"])          # strict: any mismatch raises
        del ck
    return bb.to(device)


def _is_downsample(ml):
    return len(ml) == 1 and isinstance(ml[0], nn.Conv1d)


class DiffEEGEncoder(nn.Module):
    """Backbone -> pooled multi-timestep embedding. Trainable when parameters allow it."""

    def __init__(self, backbone, probe_t=C.PROBE_T):
        super().__init__()
        self.bb = backbone
        self.register_buffer("probe_t", torch.tensor(probe_t, dtype=torch.long))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dim = backbone.model_channels * sum(backbone.channel_multipliers) * len(probe_t)

    def _encode_at(self, x, t):
        t_emb = self.bb.time_mlp(t)
        h = self.bb.init_conv(x)
        outs = []
        for ml in self.bb.down_blocks:
            if _is_downsample(ml):
                h = ml[0](h)
            else:
                for blk in ml:
                    h = blk(h, t_emb)
                outs.append(self.pool(h).squeeze(-1))
        return torch.cat(outs, dim=1)

    def forward(self, x):
        B = x.shape[0]
        return torch.cat([self._encode_at(x, t.expand(B)) for t in self.probe_t], dim=1)


def set_trainable(backbone, tune):
    """head    : backbone frozen
    partial : deepest encoder level (+ the downsample feeding it) -- the 'freeze, don't
              overwrite' setting that kept the pretraining useful in the V1 ablations
    partial2: two deepest encoder levels (Abdulkader's last_two_levels)
    full    : whole encoder path (init_conv, time_mlp, all down_blocks)
    Bottleneck/decoder are never on the embedding path, so they are never trained."""
    for p in backbone.parameters():
        p.requires_grad = False
    if tune == "head":
        return []
    if tune == "full":
        mods = [backbone.init_conv, backbone.time_mlp, backbone.down_blocks]
    else:
        need = {"partial": 1, "partial2": 2}[tune]
        blocks = list(backbone.down_blocks)
        mods, seen, i = [], 0, len(blocks) - 1
        while i >= 0 and seen < need:
            mods.append(blocks[i])
            if not _is_downsample(blocks[i]):
                seen += 1
            i -= 1
        if i >= 0 and _is_downsample(blocks[i]):   # the downsample feeding the last level taken
            mods.append(blocks[i])
    for m in mods:
        for p in m.parameters():
            p.requires_grad = True
    return [p for p in backbone.parameters() if p.requires_grad]
