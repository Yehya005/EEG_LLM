#!/usr/bin/env python3
"""Cache frozen DiffEEG embeddings for one (backbone, dataset).

    python extract.py --model diffeeg_v2 --dataset tusz
    python extract.py --model diffeeg_v1 --dataset tuev --limit 512     # smoke test

Writes store/features/<model>_<dataset>_{train,val,test}.npz with X (N, D) and y (N,).
Reads the batch files split by split in chunks, so memory stays small.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

import config as C
from guard import require_job
import data as DA
from backbones import DiffEEGEncoder, load_backbone

BATCH = {"diffeeg_v1": 256, "diffeeg_v2": 128}


def main():
    require_job()                  # heavy work: never on a login node
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(C.BACKBONES), required=True)
    ap.add_argument("--dataset", choices=sorted(DA.DATASETS), required=True)
    ap.add_argument("--limit", type=int, default=None, help="cap each split (smoke test)")
    ap.add_argument("--random-init", action="store_true",
                    help="untrained encoder, same architecture (the 'is pretraining used?' control)")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    name = a.model + ("_rand" if a.random_init else "")
    enc = DiffEEGEncoder(load_backbone(a.model, dev, pretrained=not a.random_init)).to(dev).eval()
    print(f"{name} on {a.dataset}: embedding dim {enc.dim}, device {dev}", flush=True)

    splits = DA.get_splits(a.dataset)
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / f"splits_{a.dataset}.json").write_text(json.dumps({
        "dataset": a.dataset, "seed": DA.SEED, "classes": DA.DATASETS[a.dataset]["classes"],
        "n": {k: len(v) for k, v in splits.items()},
        "per_class": {k: np.bincount([l for _, _, l in v], minlength=DA.n_classes(a.dataset)).tolist()
                      for k, v in splits.items()}}, indent=2))

    C.FEATURES.mkdir(parents=True, exist_ok=True)
    bs = BATCH[a.model]
    for split, idx in splits.items():
        idx = DA.subsample(idx, a.limit)
        t0, feats, ys = time.time(), [], []
        for i in range(0, len(idx), bs):
            xb, yb = DA.materialise(idx[i:i + bs], a.dataset, "diffeeg")
            with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                f = enc(torch.from_numpy(xb).to(dev))
            feats.append(f.float().cpu().numpy())
            ys.append(yb)
            if i and i % (bs * 100) == 0:
                print(f"    {split} {i:,}/{len(idx):,}  ({time.time() - t0:.0f}s)", flush=True)
        X, y = np.concatenate(feats), np.concatenate(ys)
        if not np.isfinite(X).all():
            raise RuntimeError(f"non-finite features in {split}")
        tag = "_smoke" if a.limit else ""
        np.savez_compressed(C.FEATURES / f"{name}_{a.dataset}_{split}{tag}.npz", X=X, y=y)
        print(f"  {split:<5} {X.shape}  classes {np.bincount(y).tolist()}  ({time.time() - t0:.0f}s)",
              flush=True)


if __name__ == "__main__":
    main()
