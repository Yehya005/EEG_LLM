#!/usr/bin/env python3
"""Encoder features of Gaussian-noise EEG: the 'noise' input condition of llm_experiment.py.

    python eegllm/extract_noise.py --model diffeeg_v2 [--random-init] --n 10000

The DiffEEG input view is z-scored per channel with the dataset's own statistics, so real inputs
have per-channel mean 0 and s.d. 1; N(0, 1) noise of the same shape (22 x 1280) is therefore the
matched control (same per-channel mean and variance, no EEG structure). The same noise windows
serve every task. Writes store/features/<model>[_rand]_noise.npz with X (n, D).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C                                        # noqa: E402
from guard import require_job                             # noqa: E402
from backbones import DiffEEGEncoder, load_backbone       # noqa: E402


def main():
    require_job()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="diffeeg_v2")
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)                                   # same random encoder as extract.py --random-init
    name = a.model + ("_rand" if a.random_init else "")
    enc = DiffEEGEncoder(load_backbone(a.model, dev, pretrained=not a.random_init)).to(dev).eval()
    g = torch.Generator().manual_seed(2026)
    feats, t0 = [], time.time()
    for i in range(0, a.n, a.batch):
        x = torch.randn(min(a.batch, a.n - i), 22, 1280, generator=g)
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            feats.append(enc(x.to(dev)).float().cpu().numpy())
    X = np.concatenate(feats)
    assert np.isfinite(X).all()
    C.FEATURES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.FEATURES / f"{name}_noise.npz", X=X)
    print(f"{name}: {X.shape} noise features in {time.time() - t0:.0f}s -> {C.FEATURES / (name + '_noise.npz')}")


if __name__ == "__main__":
    main()
