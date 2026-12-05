#!/usr/bin/env python3
"""Amplitude check: what each model actually receives, per dataset / split / class.

    sbatch jobs/diag_scale.sh [datasets...]     (default tuab5s tuev)

For the views that keep physical units (labram, cbramod = microvolts / 100) a clean EEG
window should have a per-channel std of roughly 0.1-1. Values 1e3x off mean a unit error.
"""
import sys

import numpy as np

from guard import require_job
import data as DA

N = 300            # windows per split


def main():
    require_job()
    rng = np.random.default_rng(0)
    for ds in (sys.argv[1:] or ["tuab5s", "tuev"]):
        sp = DA.get_splits(ds)
        names = DA.DATASETS[ds]["classes"]
        for split in ("train", "val", "test"):
            idx = sp[split]
            idx = [idx[i] for i in rng.choice(len(idx), min(N, len(idx)), replace=False)]
            raw, y = DA.load_raw(idx)
            print(f"\n== {ds} {split}  raw (as stored): median per-channel std {np.median(raw.std(-1)):.3g}",
                  flush=True)
            for view in ("labram", "cbramod", "biot", "reve"):
                X, y = DA.materialise(idx, ds, view)
                s = X.std(-1)                                  # (N, C)
                per_cls = "  ".join(f"{names[c]}:{np.median(s[y == c]):.3g}"
                                    for c in np.unique(y))
                print(f"   {view:<8} std median {np.median(s):.3g}  p99|x| {np.quantile(np.abs(X), .99):.3g}"
                      f"  zero-channels {np.mean(s < 1e-6):.1%}  | {per_cls}", flush=True)


if __name__ == "__main__":
    main()
