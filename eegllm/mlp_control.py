#!/usr/bin/env python3
"""Same-budget control without the LLM.

    python eegllm/mlp_control.py --task tuab5s --width 896 --epochs 4 --seed 0

The EEG-LLM's projector g (per-token 2-layer MLP into a d-dim space + positions), followed by a mean over
the EEG tokens and a linear classifier, trained exactly like the EEG-LLM: same features, subsets,
optimizer (AdamW, lr-proj, cosine with 3% warm-up), batch size, number of steps and validation
selection. If this control matches the linear probe, the EEG-LLM's deficit is caused by the LLM; if it
matches the EEG-LLM, the deficit is the optimization budget. Widths: 896 / 1536 / 2048 / 3584 are the
embedding sizes of Qwen2.5 0.5B / 1.5B / 3B / 7B.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import llm_experiment as E              # noqa: E402
import config as C                      # noqa: E402
import metrics as M                     # noqa: E402
from guard import require_job           # noqa: E402


class Control(nn.Module):
    def __init__(self, n_tok, d_in, width, n_cls):
        super().__init__()
        self.proj = E.Projector(n_tok, d_in, width)
        self.head = nn.Linear(width, n_cls)

    def forward(self, z):
        return self.head(self.proj(z).mean(1))


def main():
    require_job()
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="diffeeg_v2")
    ap.add_argument("--task", choices=sorted(E.TASKS), required=True)
    ap.add_argument("--width", type=int, default=896)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=4.0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr-proj", type=float, default=1e-3)
    ap.add_argument("--evals", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_cls = len(E.TASKS[a.task]["options"])
    key = E.primary(n_cls)
    tag = (f"{a.encoder}_{a.task}_w{a.width}_e{a.epochs:g}_lr{a.lr_proj:g}_s{a.seed}"
           f"{'_smoke' if a.smoke else ''}")
    caps = {k: (200 if a.smoke else v) for k, v in E.CAPS.items()}
    Xtr, ytr = E.load_split(a.encoder, a.task, "train", caps["train"], a.smoke)
    Xva, yva = E.load_split(a.encoder, a.task, "val", caps["val"], a.smoke)
    Xte, yte = E.load_split(a.encoder, a.task, "test", caps["test"], a.smoke)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    std = lambda X: np.clip((X - mu) / sd, -20, 20).astype(np.float32)
    nz = np.load(C.FEATURES / f"{a.encoder}_noise.npz")["X"].astype(np.float32)
    nz = nz[np.arange(len(Xte)) % len(nz)]
    Ztr, Zva, Zte, Znz = (E.to_tokens(std(X), a.encoder) for X in (Xtr, Xva, Xte, nz))
    Zmm = Zte[E.derange(len(Zte), 1234)]

    net = Control(Ztr.shape[1], Ztr.shape[2], a.width, n_cls).to(dev)
    steps = 6 if a.smoke else int(math.ceil(a.epochs * len(ytr) / a.batch))
    checks = set(np.linspace(steps / a.evals, steps, a.evals).astype(int).tolist())
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr_proj, weight_decay=0.0)
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))

    @torch.no_grad()
    def predict(Z):
        net.eval()
        return torch.cat([torch.softmax(net(torch.from_numpy(Z[i:i + 512]).to(dev)).float(), -1).cpu()
                          for i in range(0, len(Z), 512)]).numpy()

    order = np.concatenate([np.random.default_rng(a.seed + e).permutation(len(ytr))
                            for e in range(int(math.ceil(a.epochs)) + 1)])
    best, best_state, hist, t0 = -1.0, None, [], time.time()
    for step in range(1, steps + 1):
        net.train()
        b = order[(step - 1) * a.batch:step * a.batch]
        loss = F.cross_entropy(net(torch.from_numpy(Ztr[b]).to(dev)), torch.from_numpy(ytr[b]).to(dev))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        if step in checks:
            pv = predict(Zva)
            s = M.selection_score(yva, pv[:, 1] if n_cls == 2 else pv, n_cls)
            hist.append({"step": step, "loss": loss.item(), "val": s})
            print(f"  step {step}/{steps} loss {loss.item():.4f} val {s:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if s > best:
                best, best_state = s, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    pv = predict(Zva)
    thr = M.val_threshold(yva, pv[:, 1]) if n_cls == 2 else 0.5
    res = {c: E.score(yte, predict(Z), n_cls, thr)[0] for c, Z in (("real", Zte), ("noise", Znz), ("mismatch", Zmm))}
    for c, r in res.items():
        print(f"  {c:<8} " + "  ".join(f"{k}={v:.4f}" for k, v in r.items()), flush=True)
    out_dir = C.RESULTS / "eegllm_ctrl"; out_dir.mkdir(parents=True, exist_ok=True)
    out = {"tag": tag, "args": vars(a), "primary": key, "conditions": res, "history": hist, "best_val": best,
           "params": sum(p.numel() for p in net.parameters())}
    (out_dir / f"{tag}.json").write_text(json.dumps(out, indent=2))
    print(f"  saved -> {out_dir / (tag + '.json')}", flush=True)


if __name__ == "__main__":
    main()
