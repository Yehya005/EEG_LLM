#!/usr/bin/env python3
"""Frozen linear probe on cached embeddings -- benchmarking2's protocol, extended to
multi-class.

    python probe.py --dataset tusz --models diffeeg_v1,diffeeg_v2

Protocol (unchanged from benchmarking2/code/probe.py so the numbers are comparable):
standardise with train mean/std, class-balanced logistic regression, C chosen on
VALIDATION from a fixed grid, test metrics with 1,000-fold bootstrap CIs.
Writes results/probe/<dataset>_<model>.json.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

import config as C
from guard import require_job
import data as DA
import metrics as M

C_GRID = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]


def load(model, ds, split, smoke):
    d = np.load(C.FEATURES / f"{model}_{ds}_{split}{'_smoke' if smoke else ''}.npz")
    return d["X"], d["y"]


def proba(clf, Z, n_class):
    """Probabilities with one column per LABEL, even if a class was absent from training
    (predict_proba only has columns for clf.classes_, so argmax would mislabel)."""
    p = np.zeros((len(Z), n_class), dtype=np.float64)
    p[:, clf.classes_] = clf.predict_proba(Z)
    bad = ~np.isfinite(p)
    if bad.any():
        print(f"    [warn] {int(bad.any(1).sum())} non-finite probabilities -> uniform", flush=True)
        p[bad.any(1)] = 1.0 / n_class
    return p[:, 1] if n_class == 2 else p


def run(model, ds, smoke=False, frac=1.0, seed=0):
    n_class = DA.n_classes(ds)
    Xtr, ytr = load(model, ds, "train", smoke)
    if frac < 1:                   # label efficiency: same subset finetune.py uses for this seed
        keep = DA.label_fraction(ytr, frac, seed)
        Xtr, ytr = Xtr[keep], ytr[keep]
    Xva, yva = load(model, ds, "val", smoke)
    Xte, yte = load(model, ds, "test", smoke)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    # clip: a feature that is (near-)constant in train but varies in val/test would otherwise
    # explode after standardising and overflow the classifier (seen on parkinson)
    Ztr, Zva, Zte = (np.clip((Z - mu) / sd, -20, 20) for Z in (Xtr, Xva, Xte))

    val = {}
    for c in C_GRID:
        clf = LogisticRegression(max_iter=2000, C=c, class_weight="balanced")
        clf.fit(Ztr, ytr)
        val[c] = M.selection_score(yva, proba(clf, Zva, n_class), n_class)
        print(f"    C={c:<8g} val {val[c]:.4f}", flush=True)
    best = max(val, key=val.get)
    if best in (C_GRID[0], C_GRID[-1]):
        print(f"    [warn] best C={best} is at the grid boundary", flush=True)

    clf = LogisticRegression(max_iter=2000, C=best, class_weight="balanced").fit(Ztr, ytr)
    point, ci, conf = M.evaluate(yte, proba(clf, Zte, n_class), n_class)
    return {"model": model, "dataset": ds, "protocol": "frozen linear probe",
            "train_frac": frac, "seed": seed,
            "dim": int(Xtr.shape[1]), "best_C": best, "val_by_C": {str(k): v for k, v in val.items()},
            "n": {"train": len(ytr), "val": len(yva), "test": len(yte)},
            "classes": DA.DATASETS[ds]["classes"], "metrics": point, "ci95": ci, "confusion": conf}


def main():
    require_job()                  # heavy work: never on a login node
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DA.DATASETS), required=True)
    ap.add_argument("--models", default="diffeeg_v1,diffeeg_v2")
    ap.add_argument("--smoke", action="store_true", help="use the *_smoke feature files")
    ap.add_argument("--train-fracs", default="1", help="label efficiency, e.g. 0.01,0.05,0.1")
    ap.add_argument("--seeds", default="0", help="subset seeds (only used when frac < 1)")
    a = ap.parse_args()

    out = C.RESULTS / "probe"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(float(f), int(s)) for f in a.train_fracs.split(",")
            for s in (a.seeds.split(",") if float(f) < 1 else ["0"])]
    for m in a.models.split(","):
        for frac, seed in jobs:
            tag = "" if frac >= 1 else f"_frac{frac:g}_s{seed}"
            print(f"\n=== {a.dataset} / {m}{tag}: frozen linear probe ===", flush=True)
            try:
                r = run(m, a.dataset, a.smoke, frac, seed)
            except FileNotFoundError as e:
                print(f"  features missing: {e}"); continue
            print("  " + "  ".join(f"{k}={v:.4f}" for k, v in r["metrics"].items()), flush=True)
            if not a.smoke:
                (out / f"{a.dataset}_{m}{tag}.json").write_text(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
