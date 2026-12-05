#!/usr/bin/env python3
"""Train the Table IX comparison models ourselves, on our exact splits.

    python baselines.py --model cbramod --dataset tuev --seed 0
    python baselines.py --model sparcnet --dataset tuab5s --seed 1

Models
  from scratch (no pretrained weights, as their authors use them):
      eegnet, conformer                       braindecode implementations
      sttransformer                           BIOT repository, our 22-ch 256 Hz view (as benchmarking2)
      sparcnet, contrawr, cnntransformer, ffcl  BIOT repository, built and fed exactly as BIOT's
                                              benchmark (16 bipolar ch, 200 Hz) -- the source of the
                                              published TUAB/TUEV numbers for these models
  foundation models, fine-tuned from their released weights:
      biot, labram, cbramod, reve

What is shared by every model (so only the model differs):
  same windows and splits as the rest of fm_bench (data.get_splits), class-weighted
  cross-entropy, checkpoint selection on validation (AUROC binary / balanced accuracy
  multi-class), binary decision threshold chosen on validation, same metrics + bootstrap.
What is each model's own (its authors' published recipe, read from their code at the pinned
commits in config.THIRD_PARTY):
  input view, optimiser, learning rate(s), weight decay, batch size, warm-up, schedule,
  epochs, and: LaBraM's layer-wise LR decay; CBraMod's label smoothing and split LRs;
  REVE's two stages (linear probe, then full fine-tune), mixup, dropout, exponential
  warm-up and reduce-on-plateau schedule (reve_eeg src/configs/task/{tuab,tuev}.yaml).

Result -> results/baselines/<model>_<dataset>_s<seed>.json; checkpoints in store/runs.
Resumable: re-submit the same command after a time-out (it continues the current stage).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import config as C
from guard import require_job
import data as DA
import metrics as M

os.environ.setdefault("REVE_POSITIONS_PATH", str(C.REVE_POS_DIR))   # offline electrode bank


def single(view, opt, lr, wd, batch, epochs, warmup, patience=8, **kw):
    """One-stage recipe: whole model trainable, linear warm-up then cosine."""
    return dict(view=view, stages=[dict(name="train", opt=opt, lr=lr, wd=wd, batch=batch, epochs=epochs,
                                        warmup=warmup, warmup_kind="linear", sched="cosine", patience=patience,
                                        trainable="all", mixup=False, clip=1.0, **kw)])


BIOT_BENCH = dict(view="biot", opt="adam", lr=1e-3, wd=1e-5, batch=256, epochs=50, warmup=0)
RECIPES = {
    # AdamW 1e-3 / wd 1e-4, batch 128, 3 warm-up epochs + cosine (benchmarking2 supervised)
    "eegnet":         single("diffeeg", "adamw", 1e-3, 1e-4, 128, 50, 3),
    "conformer":      single("diffeeg", "adamw", 1e-3, 1e-4, 128, 50, 3),
    "sttransformer":  single("diffeeg", "adamw", 1e-3, 1e-4, 128, 50, 3),
    # BIOT benchmark (run_*_supervised.py): Adam lr 1e-3, wd 1e-5; batch 256 as in benchmarking2
    "sparcnet":       single(**BIOT_BENCH),
    "contrawr":       single(**BIOT_BENCH),
    "cnntransformer": single(**BIOT_BENCH),
    "ffcl":           single(**BIOT_BENCH),
    "biot":           single(**BIOT_BENCH),
    # LaBraM README TUAB command: AdamW 5e-4, wd 0.05, batch 64, layer decay 0.65, drop_path 0.1,
    # 5 warm-up epochs, cosine
    "labram":         single("labram", "adamw", 5e-4, 0.05, 64, 50, 5, layer_decay=0.65),
    # CBraMod finetune_main.py: AdamW, backbone lr 1e-4, head lr 1e-3*sqrt(batch/256), wd 5e-2,
    # batch 64, label smoothing 0.1, cosine, dropout 0.1, classifier 'all_patch_reps'.
    # No early stopping: their trainer runs all 50 epochs and keeps the best on validation
    # (with patience 8, TUEV stopped at epoch 10 while still under-fitted).
    "cbramod":        single("cbramod", "adamw", 1e-4, 5e-2, 64, 50, 0, patience=50,
                             head_lr=1e-3 * math.sqrt(64 / 256), label_smoothing=0.1),
}


def reve_recipe(ds):
    """reve_eeg configs: task/tuab.yaml, task/tuev.yaml, config_dt.yaml (training_mode lp+ft).
    Optimiser StableAdamW(wd 0.01, betas 0.92/0.999, eps 1e-9) -> torch AdamW with the same
    settings; ReduceLROnPlateau(max, factor 0.5, patience 5) after warm-up; grad clip 2.0.
    Their config lists LoRA, but their training script (src/dt.py) never applies it: the
    published fine-tune is full fine-tuning, which is what we run. Non-TUH datasets use TUAB's."""
    tuev = ds == "tuev"
    common = dict(opt="adamw_reve", warmup_kind="exp10", sched="plateau", mixup=True, clip=2.0)
    # Input as in their downstream loader (src/downstream_tasks/dataloader_tuh.py): volts x 1e4
    # = microvolts / 100, no z-score; TUAB 21 monopolar, TUEV the 16 bipolar TCP channels.
    # These are exactly our 'labram' and 'cbramod' views.
    return dict(view="cbramod" if tuev else "labram", stages=[
        dict(name="linear_probe", trainable="head", lr=5e-3, wd=0.1 if tuev else 0.01,
             batch=256 if tuev else 16, epochs=20, patience=5, warmup=5 if tuev else 3,
             dropout=0.5 if tuev else 0.1, **common),
        dict(name="fine_tune", trainable="all", lr=1e-4, wd=0.01,
             batch=256 if tuev else 16, epochs=50, patience=10, warmup=5,
             dropout=0.15 if tuev else 0.3, **common)])


MODELS = sorted(list(RECIPES) + ["reve"])
SCRATCH = ("eegnet", "conformer", "sttransformer", "sparcnet", "contrawr", "cnntransformer", "ffcl")


# ---------------------------------------------------------------- models
def build(name, n_cls, ds=None):
    """Returns (model, forward_fn, head_module). forward_fn(model, x) -> logits (B, n_cls).
    head_module: the part trained in a 'head'-only stage (None if no such stage)."""
    plain = lambda m, x: m(x)
    if name in ("eegnet", "conformer"):
        from braindecode.models import EEGConformer, EEGNet
        cls = EEGNet if name == "eegnet" else EEGConformer
        return cls(n_chans=22, n_outputs=n_cls, n_times=1280, sfreq=256), plain, None

    if name in ("sttransformer", "sparcnet", "contrawr", "cnntransformer", "ffcl", "biot"):
        sys.path.insert(0, str(C.SRC / "BIOT"))
    if name == "sttransformer":
        from model.st_transformer import STTransformer
        return STTransformer(emb_size=256, depth=4, n_classes=n_cls, channel_legnth=1280, n_channels=22), plain, None
    # BIOT benchmark constructors (run_multiclass_supervised.py): in_channels 16, 200 Hz,
    # 5 s = 1000 samples, token_size 200, hop_length 100 -> steps = 100 // 5
    if name == "sparcnet":
        from model.sparcnet import SPaRCNet
        return SPaRCNet(in_channels=16, sample_length=1000, n_classes=n_cls, block_layers=4, growth_rate=16,
                        bn_size=16, drop_rate=0.5, conv_bias=True, batch_norm=True), plain, None
    if name == "contrawr":
        from model.contrawr import ContraWR
        return ContraWR(in_channels=16, n_classes=n_cls, fft=200, steps=20), plain, None
    if name == "cnntransformer":
        from model.cnn_transformer import CNNTransformer
        return CNNTransformer(in_channels=16, n_classes=n_cls, fft=200, steps=20, dropout=0.2, nhead=4,
                              emb_size=256, n_segments=5), plain, None
    if name == "ffcl":
        from model.ffcl import FFCL
        return FFCL(in_channels=16, n_classes=n_cls, fft=200, steps=20, sample_length=1000,
                    shrink_steps=20), plain, None
    if name == "biot":
        from model.biot import BIOTClassifier
        m = BIOTClassifier(emb_size=256, heads=8, depth=4, n_classes=n_cls, n_channels=18, n_fft=200, hop_length=100)
        sd = torch.load(C.BIOT_CKPT, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
        sd = {(k[len("biot."):] if k.startswith("biot.") else k): v for k, v in sd.items()}
        _report("BIOT encoder", m.biot.load_state_dict(sd, strict=False))
        return m, plain, None

    if name == "labram":
        sys.path.insert(0, str(C.SRC / "LaBraM"))
        import modeling_finetune  # noqa: F401  registers labram_base_patch200_200
        from timm.models import create_model
        m = create_model("labram_base_patch200_200", pretrained=False, num_classes=n_cls,
                         drop_rate=0.0, drop_path_rate=0.1, attn_drop_rate=0.0, drop_block_rate=None,
                         use_mean_pooling=True, init_scale=0.001, use_rel_pos_bias=False,
                         use_abs_pos_emb=True, init_values=0.1, qkv_bias=False)
        ck = torch.load(C.LABRAM_CKPT, map_location="cpu", weights_only=False)
        sd = ck.get("model", ck.get("state_dict", ck))
        sd = {k[len("student."):]: v for k, v in sd.items() if k.startswith("student.")} or sd
        sd = {k: v for k, v in sd.items() if not k.startswith(("head.", "lm_head."))
              and "relative_position_index" not in k and k not in ("mask_token", "logit_scale")}
        _report("LaBraM", m.load_state_dict(sd, strict=False))
        m.register_buffer("_input_chans", torch.tensor(labram_input_chans(LABRAM_NAMES()), dtype=torch.long),
                          persistent=False)

        def fwd(m, x):
            b, c, L = x.shape
            return m(x.reshape(b, c, L // 200, 200), input_chans=m._input_chans)
        return m, fwd, None

    if name == "cbramod":
        sys.path.insert(0, str(C.SRC / "CBraMod"))
        from einops.layers.torch import Rearrange
        from models.cbramod import CBraMod
        bb = CBraMod(in_dim=200, out_dim=200, d_model=200, dim_feedforward=800, seq_len=30, n_layer=12, nhead=8)
        _report("CBraMod", bb.load_state_dict(torch.load(C.CBRAMOD_CKPT, map_location="cpu"), strict=True))
        bb.proj_out = nn.Identity()
        P, drop = 5, 0.1                                   # 5 one-second patches per 5 s window
        head = nn.Sequential(                              # their 'all_patch_reps' classifier
            Rearrange("b c s d -> b (c s d)"),
            nn.Linear(16 * P * 200, P * 200), nn.ELU(), nn.Dropout(drop),
            nn.Linear(P * 200, 200), nn.ELU(), nn.Dropout(drop),
            nn.Linear(200, n_cls))
        m = nn.ModuleDict({"backbone": bb, "classifier": head})

        def fwd(m, x):
            b, c, L = x.shape
            return m["classifier"](m["backbone"](x.reshape(b, c, L // 200, 200)))
        return m, fwd, None

    if name == "reve":
        return build_reve(n_cls, ds)
    raise ValueError(name)


class ReveHead(nn.Module):
    """REVE's downstream classifier with pooling 'no' (reve_eeg src/models/classifier.py): a
    learned query attends over all encoder tokens; the attended context plus every token is
    flattened, RMS-normalised, dropped out and linearly classified."""

    def __init__(self, n_tokens, dim, n_cls):
        super().__init__()
        self.dim = dim
        self.cls_query_token = nn.Parameter(torch.randn(1, 1, dim))
        self.norm = nn.RMSNorm((n_tokens + 1) * dim)
        self.dropout = nn.Dropout(0.0)
        self.linear = nn.Linear((n_tokens + 1) * dim, n_cls)

    def forward(self, x):                                   # x: (B, L, D)
        q = self.cls_query_token.expand(x.shape[0], -1, -1)
        att = torch.softmax(q @ x.transpose(-1, -2) / self.dim ** 0.5, dim=-1)
        z = torch.cat([att @ x, x], dim=-2).flatten(1)
        return self.linear(self.dropout(self.norm(z)))


def build_reve(n_cls, ds=None):
    from braindecode.models import REVE
    if ds == "tuev":             # 16 bipolar channels; position = mean of the two electrodes,
        pairs = [DA.TCP_PAIRS[i] for i in DA.BIOT16_IDX]   # as reve_eeg position_utils does
        names = sorted({c for p in pairs for c in p})
    else:
        pairs, names = None, DA.TARGET_CHANNELS[:DA.LABRAM_N_CH]
    n_ch = len(pairs) if pairs else len(names)
    enc = REVE(n_outputs=n_cls, n_chans=n_ch, n_times=1000, sfreq=200,
               chs_info=[{"ch_name": c} for c in names])
    if pairs:
        mono = dict(zip(names, enc.get_positions(names)))
        if len(mono) != len(names):
            raise RuntimeError("REVE position bank is missing a TCP electrode")
        enc.default_pos = torch.stack([(mono[a] + mono[b]) / 2 for a, b in pairs])
    sd = _reve_state_dict()
    sd = {k: v for k, v in sd.items() if not k.startswith(("final_layer.", "_position_bank."))}
    query = sd.pop("cls_query_token", None)      # pretrained pooling query: belongs to the head
    res = enc.load_state_dict(sd, strict=False)
    missing = [k for k in res.missing_keys if not k.startswith(("final_layer.", "_position_bank."))]
    _report("REVE", (missing, res.unexpected_keys))
    if missing or res.unexpected_keys:
        raise RuntimeError(f"REVE weights do not match the encoder: missing {missing[:5]}, "
                           f"unexpected {res.unexpected_keys[:5]} -- refusing to train a partly random model")
    enc.final_layer = nn.Identity()
    with torch.no_grad():
        L, D = enc(torch.zeros(1, n_ch, 1000), return_output=True)[-1].shape[1:]
    head = ReveHead(L, D, n_cls)
    if query is not None:
        with torch.no_grad():
            head.cls_query_token.copy_(query.reshape(head.cls_query_token.shape))
        print("  REVE pretrained cls_query_token -> head", flush=True)
    m = nn.ModuleDict({"encoder": enc, "head": head})
    return m, lambda m, x: m["head"](m["encoder"](x, return_output=True)[-1]), head


def _reve_state_dict():
    """Weights downloaded once on a login node into C.REVE_DIR (see setup_reve.sh)."""
    d = C.REVE_DIR
    for f in ("model.safetensors", "pytorch_model.bin", "reve_base.pth", "model.pth"):
        p = d / f
        if p.exists():
            if p.suffix == ".safetensors":
                from safetensors.torch import load_file
                sd = load_file(str(p))
            else:
                sd = torch.load(p, map_location="cpu", weights_only=False)
                sd = sd.get("model", sd.get("state_dict", sd))
            break
    else:
        raise FileNotFoundError(f"no REVE weights in {d} -- run setup_reve.sh on a login node")
    out = {}
    for k, v in sd.items():
        for pre in ("module.", "model.", "encoder."):
            if k.startswith(pre):
                k = k[len(pre):]
        out[k] = v
    return out


def labram_input_chans(names):
    """LaBraM's utils.get_input_chans, using the standard_1020 list read straight from their
    utils.py source (importing that module pulls in tensorboardX etc. for one lookup)."""
    import ast
    tree = ast.parse((C.SRC / "LaBraM" / "utils.py").read_text(encoding="utf-8"))
    table = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and any(getattr(t, "id", None) == "standard_1020" for t in n.targets))
    return [0] + [table.index(c) + 1 for c in names]          # 0 = cls token


def LABRAM_NAMES():
    rename = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
    return [rename.get(c, c) for c in DA.TARGET_CHANNELS[:DA.LABRAM_N_CH]]


def backbone_params(name, m):
    """Pretrained-encoder size, the 'Params' column of Table IX (heads excluded)."""
    if name == "cbramod":
        return sum(p.numel() for p in m["backbone"].parameters())
    if name == "reve":
        return sum(p.numel() for p in m["encoder"].parameters())
    if name == "biot":
        return sum(p.numel() for p in m.biot.parameters())
    if name == "labram":
        return sum(p.numel() for n, p in m.named_parameters() if not n.startswith("head."))
    return sum(p.numel() for p in m.parameters())


def _report(what, res):
    miss, unexp = (res.missing_keys, res.unexpected_keys) if hasattr(res, "missing_keys") else res
    print(f"  {what} weights loaded (missing {len(miss)}, unexpected {len(unexp)})", flush=True)


# ---------------------------------------------------------------- optimisers
def labram_param_groups(model, lr, wd, decay):
    """LaBraM's layer-wise LR decay, re-implemented from optim_factory.py at the pinned
    commit (their file imports an optimiser that current timm no longer ships)."""
    n = model.get_num_layers()
    n_max = n + 2
    scales = [decay ** (n + 1 - i) for i in range(n_max)]
    skip = model.no_weight_decay() if hasattr(model, "no_weight_decay") else set()

    def layer_id(name):
        if name in ("cls_token", "mask_token", "pos_embed") or name.startswith("patch_embed"):
            return 0
        if name.startswith("rel_pos_bias"):
            return n_max - 1
        if name.startswith("blocks"):
            return int(name.split(".")[1]) + 1
        return n_max - 1

    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_decay = p.ndim <= 1 or name.endswith(".bias") or name in skip
        lid = layer_id(name)
        key = (lid, no_decay)
        if key not in groups:
            groups[key] = {"params": [], "weight_decay": 0.0 if no_decay else wd, "lr": lr * scales[lid]}
        groups[key]["params"].append(p)
    return list(groups.values())


def make_optimizer(name, model, st):
    params = [p for p in model.parameters() if p.requires_grad]
    if name == "labram":
        return torch.optim.AdamW(labram_param_groups(model, st["lr"], st["wd"], st["layer_decay"]), lr=st["lr"])
    if name == "cbramod":
        return torch.optim.AdamW([
            {"params": model["backbone"].parameters(), "lr": st["lr"]},
            {"params": model["classifier"].parameters(), "lr": st["head_lr"]}], weight_decay=st["wd"])
    if st["opt"] == "adamw_reve":
        return torch.optim.AdamW(params, lr=st["lr"], weight_decay=st["wd"], betas=(0.92, 0.999), eps=1e-9)
    if st["opt"] == "adam":
        return torch.optim.Adam(params, lr=st["lr"], weight_decay=st["wd"])
    return torch.optim.AdamW(params, lr=st["lr"], weight_decay=st["wd"])


# ---------------------------------------------------------------- main
def main():
    require_job()                  # heavy work: never on a login node
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--dataset", choices=sorted(DA.DATASETS), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None, help="override every stage (smoke tests)")
    ap.add_argument("--limit", type=int, default=None, help="cap each split (smoke tests)")
    ap.add_argument("--no-class-weights", action="store_true",
                    help="plain cross-entropy, as the CBraMod/REVE authors use (ablation; tag '_nocw')")
    a = ap.parse_args()
    recipe = reve_recipe(a.dataset) if a.model == "reve" else RECIPES[a.model]
    stages = [dict(s) for s in recipe["stages"]]
    if a.epochs:
        for s in stages:
            s["epochs"] = a.epochs
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_cls = DA.n_classes(a.dataset)
    tag = f"{a.model}_{a.dataset}_s{a.seed}{'_nocw' if a.no_class_weights else ''}{'_smoke' if a.limit else ''}"
    run_dir = C.RUNS / "baselines" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{tag}] device={dev} view={recipe['view']} stages={[s['name'] for s in stages]}", flush=True)

    # data in the model's own input view, held in RAM (converted in chunks)
    t0, T = time.time(), {}
    for k, idx in DA.get_splits(a.dataset).items():
        idx = DA.subsample(idx, a.limit)
        xs, ys = [], []
        for i in range(0, len(idx), 4000):
            x, y = DA.materialise(idx[i:i + 4000], a.dataset, recipe["view"])
            xs.append(torch.from_numpy(x)); ys.append(torch.from_numpy(y))
        T[k] = (torch.cat(xs), torch.cat(ys))
        print(f"  {k:<5} {tuple(T[k][0].shape)}  classes {np.bincount(T[k][1].numpy(), minlength=n_cls).tolist()}",
              flush=True)
    print(f"  data ready in {time.time() - t0:.0f}s", flush=True)

    model, fwd, head = build(a.model, n_cls, a.dataset)
    model = model.to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  {a.model}: {n_params:,} params", flush=True)

    ytr = T["train"][1].numpy()
    cw = torch.tensor(len(ytr) / (n_cls * np.maximum(np.bincount(ytr, minlength=n_cls), 1)),
                      dtype=torch.float32, device=dev)
    weighted = DA.use_class_weights(a.dataset) and not a.no_class_weights
    if not weighted:
        cw = None
    print(f"  loss: {'class-weighted' if weighted else 'plain'} cross-entropy", flush=True)
    Xtr, Ytr = T["train"]
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")

    @torch.no_grad()
    def predict(split):
        model.eval()
        X, y = T[split]
        P = []
        for i in range(0, len(X), 256):
            with torch.autocast(**amp):
                P.append(torch.softmax(fwd(model, X[i:i + 256].to(dev)).float(), 1).cpu())
        P = torch.cat(P).numpy()
        return (P[:, 1] if n_cls == 2 else P), y.numpy()

    ck_path, best_path = run_dir / "ckpt.pt", run_dir / "best.pt"
    state = {"stage": 0, "epoch": 0, "best": -1.0, "bad": 0, "hist": []}
    resume = torch.load(ck_path, map_location="cpu", weights_only=False) if ck_path.exists() else None
    if resume:
        model.load_state_dict(resume["model"])
        state = {k: resume[k] for k in state}
        torch.set_rng_state(resume["rng"])
        print(f"  resuming stage {state['stage']} at epoch {state['epoch']} (best val {state['best']:.4f})", flush=True)

    for si in range(state["stage"], len(stages)):
        st = stages[si]
        for p in model.parameters():                     # 'head' stage: encoder frozen
            if p.is_floating_point():                    # BIOT keeps an integer index tensor as a parameter
                p.requires_grad = st["trainable"] == "all"
        if st["trainable"] == "head":
            for p in head.parameters():
                p.requires_grad = True
        if head is not None and "dropout" in st:
            head.dropout.p = st["dropout"]
        opt = make_optimizer(a.model, model, st)
        base_lrs = [g["lr"] for g in opt.param_groups]
        plateau = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5)
                   if st["sched"] == "plateau" else None)
        if resume and si == resume["stage"] and "opt" in resume:
            opt.load_state_dict(resume["opt"])
            if plateau and resume.get("plateau"):
                plateau.load_state_dict(resume["plateau"])
        lossf = nn.CrossEntropyLoss(weight=cw, label_smoothing=st.get("label_smoothing", 0.0))
        steps = max(1, len(Xtr) // st["batch"])
        trainable = [p for p in model.parameters() if p.requires_grad]
        print(f"  == stage '{st['name']}': {sum(p.numel() for p in trainable):,} trainable params, "
              f"lr {st['lr']}, batch {st['batch']}, epochs {st['epochs']}", flush=True)

        def lr_factor(t):        # t = fractional epoch
            w = st["warmup"]
            if t < w:
                return t / w if st["warmup_kind"] == "linear" else (10 ** (t / w) - 1) / 9
            if st["sched"] == "cosine":
                return 0.5 * (1 + math.cos(math.pi * (t - w) / max(st["epochs"] - w, 1e-8)))
            return None          # plateau: leave lr to ReduceLROnPlateau

        start = state["epoch"] if si == state["stage"] else 0
        for ep in range(start, st["epochs"]):
            if state["bad"] >= st["patience"]:
                break
            model.train(); t0, losses = time.time(), []
            order = torch.randperm(len(Xtr))
            for it in range(steps):
                f = lr_factor(ep + it / steps)
                if f is not None:
                    for g, b0 in zip(opt.param_groups, base_lrs):
                        g["lr"] = max(b0 * f, 1e-9)
                b = order[it * st["batch"]:(it + 1) * st["batch"]]
                x, y = Xtr[b].to(dev, non_blocking=True), Ytr[b].to(dev, non_blocking=True)
                with torch.autocast(**amp):
                    if st["mixup"]:                      # REVE: mix inputs, mix the two losses
                        mm, perm = random.random(), torch.randperm(len(x), device=x.device)
                        out = fwd(model, mm * x + (1 - mm) * x[perm]).float()
                        loss = mm * lossf(out, y) + (1 - mm) * lossf(out, y[perm])
                    else:
                        loss = lossf(fwd(model, x).float(), y)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at epoch {ep}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(trainable, st["clip"])
                if not torch.isfinite(gn):
                    opt.zero_grad(set_to_none=True); continue
                opt.step(); losses.append(loss.item())
            pv, yv = predict("val")
            score = M.selection_score(yv, pv, n_cls)
            if plateau and ep + 1 > st["warmup"]:
                plateau.step(score)
            state["hist"].append({"stage": st["name"], "epoch": ep, "val": score,
                                  "loss": float(np.mean(losses)) if losses else None})
            print(f"  [{st['name']}] ep {ep:02d} loss {np.mean(losses):.4f}  val {score:.4f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
            if score > state["best"]:
                state["best"], state["bad"] = score, 0
                torch.save({"model": model.state_dict(), "stage": st["name"], "epoch": ep, "val": score}, best_path)
            else:
                state["bad"] += 1
            state["epoch"] = ep + 1
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "plateau": plateau.state_dict() if plateau else None,
                        "rng": torch.get_rng_state(), **state}, ck_path)
        # next stage starts from the best weights so far, with fresh patience
        if si + 1 < len(stages):
            model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=False)["model"])
            state.update(stage=si + 1, epoch=0, bad=0)
            resume = None
            torch.save({"model": model.state_dict(), "rng": torch.get_rng_state(), **state}, ck_path)

    bs = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(bs["model"])
    pv, yv = predict("val")
    thr = M.val_threshold(yv, pv) if n_cls == 2 else 0.5
    pt, yt = predict("test")
    point, ci, conf = M.evaluate(yt, pt, n_cls, thr)
    point05 = M.evaluate(yt, pt, n_cls)[0] if n_cls == 2 else None
    res = {"model": a.model, "dataset": a.dataset, "seed": a.seed, "params": int(n_params),
           "params_backbone": int(backbone_params(a.model, model)), "class_weights": weighted,
           "protocol": ("trained from scratch" if a.model in SCRATCH else "fine-tuned from released weights")
                       + " (authors' recipe)",
           "recipe": recipe, "selection": "val AUROC" if n_cls == 2 else "val balanced accuracy",
           "threshold": thr, "best_stage": bs.get("stage"), "best_epoch": int(bs["epoch"]),
           "best_val": float(bs["val"]), "n": {k: int(len(v[1])) for k, v in T.items()},
           "classes": DA.DATASETS[a.dataset]["classes"], "metrics": point, "metrics_thr05": point05,
           "ci95": ci, "confusion": conf, "history": state["hist"]}
    out = C.RESULTS / "baselines"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{tag}.json").write_text(json.dumps(res, indent=2))
    print("\n  TEST  " + "  ".join(f"{k}={v:.4f}" for k, v in point.items()), flush=True)
    print(f"  saved -> {out / (tag + '.json')}", flush=True)


if __name__ == "__main__":
    main()
