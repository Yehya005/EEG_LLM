#!/usr/bin/env python3
"""Adapt a DiffEEG backbone to one dataset, optionally with Stage-I domain SSL.

    python finetune.py --model diffeeg_v2 --dataset siena --tune partial --ssl flip --seed 0
    python finetune.py --model diffeeg_v1 --dataset tuev  --tune head   --limit 2000 --epochs 2  # smoke

--tune   head | partial | partial2 | full        (see backbones.set_trainable)
--ssl    none | flip | band | both               Stage-I auxiliary tasks, trained jointly:
           flip : mirror left/right hemisphere channels in half the batch, predict which
           band : zero one of 5 EEG bands (delta..gamma) in the spectrum, predict which
         loss = CE(main) + w_ssl * (CE(flip) and/or CE(band))
         In the V1 6-seed ablation only flip gave a real gain (+0.06 Siena per-patient
         AUROC); band did not, and combining the two diluted it. Test flip first.

Same splits as the probe (data.get_splits). Model selection on VALIDATION (AUROC for
binary, balanced accuracy for multi-class), then one test evaluation with bootstrap CIs.
Result -> results/finetune/<tag>.json; checkpoints -> store/runs/<tag>/ (resumable).
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C
from guard import require_job
import data as DA
import metrics as M
from backbones import DiffEEGEncoder, _is_downsample, load_backbone, set_trainable

FS = 256
BANDS = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 64)]
# homologous left/right pairs in data.TARGET_CHANNELS order:
# FP1/FP2 F3/F4 C3/C4 P3/P4 O1/O2 F7/F8 T3/T4 T5/T6 A1/A2 (midline FZ CZ PZ + ROC stay)
LR_PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13), (14, 15), (16, 17)]


class Standardize(nn.Module):
    def __init__(self, mu, sd):
        super().__init__()
        self.register_buffer("mu", mu.detach().clone())
        self.register_buffer("sd", sd.detach().clone())

    def forward(self, z):
        return (z - self.mu) / self.sd


def make_head(d, n_cls, hidden=256, dropout=0.4):
    """The paper's classifier head."""
    return nn.Sequential(
        nn.Linear(d, hidden * 2), nn.BatchNorm1d(hidden * 2), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden * 2, hidden), nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(dropout / 2),
        nn.Linear(hidden, n_cls))


def band_stop(x, masks):
    k = torch.randint(0, len(BANDS), (x.shape[0],), device=x.device)
    Xf = torch.fft.rfft(x.float(), dim=-1).masked_fill(masks[k][:, None, :], 0)
    return torch.fft.irfft(Xf, n=x.shape[-1], dim=-1), k


def lr_flip(x, perm):
    lab = (torch.rand(x.shape[0], device=x.device) < 0.5).long()
    return torch.where(lab[:, None, None].bool(), x[:, perm, :], x), lab


def main():
    require_job()                  # heavy work: never on a login node
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(C.BACKBONES), required=True)
    ap.add_argument("--dataset", choices=sorted(DA.DATASETS), required=True)
    ap.add_argument("--tune", choices=["head", "partial", "partial2", "full"], default="partial")
    ap.add_argument("--ssl", choices=["none", "flip", "band", "both"], default="none")
    ap.add_argument("--w-ssl", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=12, help="in validation checks, not epochs")
    ap.add_argument("--evals-per-epoch", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--lr-backbone", type=float, default=None, help="default 0.01 x lr-head (paper III-E)")
    ap.add_argument("--probe-t", default=",".join(map(str, C.PROBE_T)),
                    help="comma-separated timesteps; '50' alone is ~5x cheaper and, per the "
                         "benchmark ablation, within 0.002 AUROC of all five")
    ap.add_argument("--random-init", action="store_true", help="control: untrained encoder")
    ap.add_argument("--limit", type=int, default=None, help="cap each split (smoke test)")
    ap.add_argument("--llrd", type=float, default=None,
                    help="layer-wise lr decay: deepest encoder level gets --lr-backbone, each "
                         "shallower level x this factor (e.g. 0.75)")
    ap.add_argument("--lpft-epochs", type=int, default=0,
                    help="LP-FT: train only the head for this many epochs, then unfreeze the backbone")
    ap.add_argument("--train-frac", type=float, default=1.0,
                    help="label efficiency: class-stratified fraction of the training labels "
                         "(same optimiser-step budget and schedule as the full-data run)")
    a = ap.parse_args()

    lrb_custom = a.lr_backbone is not None          # ablation runs; kept out of Table IX
    if a.lr_backbone is None:
        a.lr_backbone = 0.01 * a.lr_head
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_cls = DA.n_classes(a.dataset)
    probe_t = [int(t) for t in a.probe_t.split(",")]
    tag = (f"{a.model}{'_rand' if a.random_init else ''}_{a.dataset}_{a.tune}_ssl-{a.ssl}"
           f"{'' if probe_t == C.PROBE_T else '_t' + '-'.join(map(str, probe_t))}"
           f"{f'_lrb{a.lr_backbone:g}' if lrb_custom else ''}"
           f"{f'_llrd{a.llrd:g}' if a.llrd else ''}{f'_lpft{a.lpft_epochs}' if a.lpft_epochs else ''}"
           f"{f'_frac{a.train_frac:g}' if a.train_frac < 1 else ''}_s{a.seed}"
           f"_r2{'_smoke' if a.limit else ''}")
    run_dir = C.RUNS / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{tag}] device={dev}", flush=True)

    # ---- data (same subsets as the probe), held in RAM as normalized float32
    t0 = time.time()
    splits = DA.get_splits(a.dataset)
    tensors = {}
    n_train_full = len(DA.subsample(splits["train"], a.limit))
    for k, idx in splits.items():
        idx = DA.subsample(idx, a.limit)
        if k == "train" and a.train_frac < 1:
            idx = [idx[i] for i in DA.label_fraction([l for _, _, l in idx], a.train_frac, a.seed)]
        X, y = DA.materialise(idx, a.dataset, "diffeeg")
        tensors[k] = (torch.from_numpy(X), torch.from_numpy(y))
        print(f"  {k:<5} {tuple(X.shape)}  classes {np.bincount(y, minlength=n_cls).tolist()}", flush=True)
    print(f"  data loaded in {time.time() - t0:.0f}s", flush=True)

    # ---- model
    bb = load_backbone(a.model, dev, pretrained=not a.random_init)
    bb_params = set_trainable(bb, a.tune)
    bb_ids = {id(p) for p in bb_params}       # saved in checkpoints even while frozen (LP-FT)
    enc = DiffEEGEncoder(bb, probe_t).to(dev)
    # z-score the embedding with train statistics before the head, as the linear probe does
    with torch.no_grad(), torch.autocast(**dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")):
        Xs = tensors["train"][0][torch.randperm(len(tensors["train"][0]))[:2048]]
        Z = torch.cat([enc(Xs[i:i + 256].to(dev)).float() for i in range(0, len(Xs), 256)])
    head = nn.Sequential(Standardize(Z.mean(0), Z.std(0) + 1e-6), make_head(enc.dim, n_cls)).to(dev)
    del Xs, Z
    ssl_heads = nn.ModuleDict()
    if a.ssl in ("flip", "both"):
        ssl_heads["flip"] = nn.Linear(enc.dim, 2)
    if a.ssl in ("band", "both"):
        ssl_heads["band"] = nn.Linear(enc.dim, len(BANDS))
    ssl_heads.to(dev)
    if a.ssl != "none" and a.tune == "head":
        print("  [note] SSL with a frozen backbone only trains the SSL heads: it cannot change "
              "the embedding, so expect no effect.", flush=True)
    print(f"  embedding {enc.dim}-d | trainable backbone params "
          f"{sum(p.numel() for p in bb_params):,} / {sum(p.numel() for p in bb.parameters()):,}", flush=True)

    groups = [{"params": list(head.parameters()) + list(ssl_heads.parameters()), "lr": a.lr_head}]
    if bb_params and a.llrd:
        # depth of each encoder module: time_mlp/init_conv = 0, then +1 per resolution level
        depth, level = {}, 0
        for m in (bb.time_mlp, bb.init_conv):
            depth[m] = 0
        for ml in bb.down_blocks:
            if not _is_downsample(ml):
                level += 1
            depth[ml] = level
        for m, d in depth.items():
            ps = [p for p in m.parameters() if p.requires_grad]
            if ps:
                groups.append({"params": ps, "lr": a.lr_backbone * a.llrd ** (level - d)})
        print("  layer-wise lr decay: " + ", ".join(f"{g['lr']:.2g}" for g in groups[1:]), flush=True)
    elif bb_params:
        groups.append({"params": bb_params, "lr": a.lr_backbone})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-6)

    ytr = tensors["train"][1].numpy()
    cw = len(ytr) / (n_cls * np.maximum(np.bincount(ytr, minlength=n_cls), 1))
    weighted = DA.use_class_weights(a.dataset)
    ce = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=dev) if weighted else None)
    print(f"  loss: {'class-weighted' if weighted else 'plain'} cross-entropy", flush=True)
    masks = torch.stack([(torch.fft.rfftfreq(1280, 1 / FS) >= lo) & (torch.fft.rfftfreq(1280, 1 / FS) < hi)
                         for lo, hi in BANDS]).to(dev)
    perm = list(range(22))
    for i, j in LR_PAIRS:
        perm[i], perm[j] = j, i
    perm = torch.tensor(perm, device=dev)
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")

    def trainable_state():
        return {"head": head.state_dict(), "ssl": ssl_heads.state_dict(),
                "bb": {n: p.detach().cpu().clone() for n, p in bb.named_parameters() if id(p) in bb_ids}}

    def load_trainable(s):
        head.load_state_dict(s["head"]); ssl_heads.load_state_dict(s["ssl"])
        with torch.no_grad():
            for n, p in bb.named_parameters():
                if n in s["bb"]:
                    p.copy_(s["bb"][n].to(dev))

    @torch.no_grad()
    def predict(split):
        head.eval(); enc.eval()
        X, y = tensors[split]
        P = []
        for i in range(0, len(X), 256):
            with torch.autocast(**amp):
                P.append(torch.softmax(head(enc(X[i:i + 256].to(dev))).float(), 1).cpu())
        P = torch.cat(P).numpy()
        return (P[:, 1] if n_cls == 2 else P), y.numpy()

    # ---- resume
    start, best, bad, hist = 1, -1.0, 0, []
    ck_path, best_path = run_dir / "ckpt.pt", run_dir / "best.pt"
    if ck_path.exists():
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        load_trainable(ck["state"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, bad, hist = ck["epoch"] + 1, ck["best"], ck["bad"], ck["hist"]
        torch.set_rng_state(ck["rng"])
        print(f"  resumed after epoch {ck['epoch']} (best val {best:.4f})", flush=True)

    # ---- train
    Xtr, Ytr = tensors["train"]
    for ep in range(start, a.epochs + 1):
        if bad >= a.patience:
            break
        head.train(); ssl_heads.train(); enc.eval()   # backbone dropout off, as in the V2 scripts
        train_bb = bool(bb_params) and ep > a.lpft_epochs     # LP-FT: head only at first
        for p in bb_params:
            p.requires_grad = train_bb                        # frozen params get no grad, no decay
        if a.lpft_epochs and ep in (1, a.lpft_epochs + 1):
            print(f"  LP-FT: epoch {ep} -> backbone {'trainable' if train_bb else 'frozen'}", flush=True)
        t0, run = time.time(), {"main": 0.0, "flip": 0.0, "band": 0.0, "n": 0}
        order = torch.randperm(len(Xtr))
        if a.train_frac < 1:     # one 'epoch' = as many steps as a full-data epoch (subset repeated)
            reps = -(-n_train_full // len(Xtr))
            order = torch.cat([torch.randperm(len(Xtr)) for _ in range(reps)])[:n_train_full]
        n_steps = max(1, len(order) // a.batch)
        # small subsets are seen many times per 'epoch': validate more often (x 1/sqrt(frac))
        n_evals = min(n_steps, max(1, int(round(a.evals_per_epoch / math.sqrt(a.train_frac)))))
        checks = {int(round(n_steps * (k + 1) / n_evals)) for k in range(n_evals)}
        for step in range(n_steps):
            i = step * a.batch
            b = order[i:i + a.batch]
            x, y = Xtr[b].to(dev, non_blocking=True), Ytr[b].to(dev, non_blocking=True)
            with torch.autocast(**amp):
                if train_bb:
                    feat = enc(x)
                else:
                    with torch.no_grad():
                        feat = enc(x)
                loss = l_main = ce(head(feat), y)
                if "flip" in ssl_heads:
                    xf, lf = lr_flip(x, perm)
                    l_flip = F.cross_entropy(ssl_heads["flip"](enc(xf)), lf)
                    loss = loss + a.w_ssl * l_flip; run["flip"] += l_flip.item()
                if "band" in ssl_heads:
                    xb, lb = band_stop(x, masks)
                    l_band = F.cross_entropy(ssl_heads["band"](enc(xb)), lb)
                    loss = loss + a.w_ssl * l_band; run["band"] += l_band.item()
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {ep}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
            opt.step()
            run["main"] += l_main.item(); run["n"] += 1
            if step + 1 in checks:
                pv, yv = predict("val")
                head.train(); ssl_heads.train()
                score = M.selection_score(yv, pv, n_cls)
                n, at = max(run["n"], 1), round(ep - 1 + (step + 1) / n_steps, 2)
                hist.append({"epoch": at, "loss_main": run["main"] / n, "loss_flip": run["flip"] / n,
                             "loss_band": run["band"] / n, "val": score})
                print(f"  ep {at:5.2f} | main {run['main']/n:.4f} flip {run['flip']/n:.4f} "
                      f"band {run['band']/n:.4f} | val {score:.4f} | {time.time() - t0:.0f}s", flush=True)
                if score > best:
                    best, bad = score, 0
                    torch.save({"state": trainable_state(), "epoch": at, "val": score}, best_path)
                else:
                    bad += 1
                if bad >= a.patience:
                    break
        sched.step()
        torch.save({"state": trainable_state(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep, "best": best, "bad": bad, "hist": hist,
                    "rng": torch.get_rng_state()}, ck_path)

    # ---- test once, with the validation-selected weights
    bs = torch.load(best_path, map_location="cpu", weights_only=False)
    load_trainable(bs["state"])
    pv, yv = predict("val")
    thr = M.val_threshold(yv, pv) if n_cls == 2 else 0.5
    pt, yt = predict("test")
    point, ci, conf = M.evaluate(yt, pt, n_cls, thr)
    point05 = M.evaluate(yt, pt, n_cls)[0] if n_cls == 2 else None
    res = {"model": a.model, "dataset": a.dataset, "tune": a.tune, "ssl": a.ssl, "w_ssl": a.w_ssl,
           "class_weights": weighted, "lr_backbone": a.lr_backbone, "lr_backbone_custom": lrb_custom,
           "seed": a.seed, "random_init": a.random_init, "probe_t": probe_t,
           "protocol": f"fine-tune ({a.tune}, ssl={a.ssl})",
           "selection": "val AUROC" if n_cls == 2 else "val balanced accuracy",
           "best_epoch": float(bs["epoch"]), "best_val": float(bs["val"]), "threshold": thr,
           "n": {k: int(len(v[1])) for k, v in tensors.items()}, "train_frac": a.train_frac, "llrd": a.llrd, "lpft_epochs": a.lpft_epochs,
           "classes": DA.DATASETS[a.dataset]["classes"], "args": vars(a),
           "metrics": point, "metrics_thr05": point05, "ci95": ci, "confusion": conf, "history": hist}
    out = C.RESULTS / "finetune"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{tag}.json").write_text(json.dumps(res, indent=2))
    print("\n  TEST  " + "  ".join(f"{k}={v:.4f}" for k, v in point.items()), flush=True)
    print(f"  saved -> {out / (tag + '.json')}", flush=True)


if __name__ == "__main__":
    main()
