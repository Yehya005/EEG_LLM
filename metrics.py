"""Metrics shared by probe.py and finetune.py, with bootstrap 95% CIs.

Binary: the set the DiffEEG paper and benchmarking2 report (threshold 0.5).
Multi-class (TUEV): the set BIOT / LaBraM / CBraMod report -- balanced accuracy,
Cohen's kappa, weighted F1 -- plus accuracy and macro F1.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             cohen_kappa_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

N_BOOT = 1000


def val_threshold(y_val, p_val):
    """Decision threshold chosen on VALIDATION (Youden's J = max balanced accuracy).
    0.5 is arbitrary once class weights / label smoothing have shifted the scores; picking
    the threshold on validation and applying it once to test never looks at test labels."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y_val, p_val, drop_intermediate=False)   # keep every cut point
    ok = np.isfinite(thr)
    fpr, tpr, thr = fpr[ok], tpr[ok], thr[ok]
    j = tpr - fpr
    best = np.flatnonzero(np.isclose(j, j.max()))       # thr is sorted high -> low
    hi = thr[best[0]]                                    # every t in (lo, hi] gives the best J
    lo = thr[best[-1] + 1] if best[-1] + 1 < len(thr) else 0.0
    # Take the middle of that interval, not its edge: on a perfectly separable validation set
    # the edge sits exactly on the lowest positive score, the strictest possible cut.
    return float(min(max((hi + lo) / 2, 0.0), 1.0))


def binary(y, prob, thr=0.5):
    p = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"accuracy": float(accuracy_score(y, p)),
            "balanced_accuracy": float(balanced_accuracy_score(y, p)),
            "roc_auc": float(roc_auc_score(y, prob)),
            "pr_auc": float(average_precision_score(y, prob)),
            "f1_pos": float(f1_score(y, p, zero_division=0)),
            "f1_weighted": float(f1_score(y, p, average="weighted", zero_division=0)),
            "f1_macro": float(f1_score(y, p, average="macro", zero_division=0)),
            "precision": float(precision_score(y, p, zero_division=0)),
            "sensitivity": float(recall_score(y, p, zero_division=0)),
            "specificity": float(tn / max(tn + fp, 1))}


def multiclass(y, prob):
    p = prob.argmax(1)
    return {"accuracy": float(accuracy_score(y, p)),
            "balanced_accuracy": float(balanced_accuracy_score(y, p)),
            "cohen_kappa": float(cohen_kappa_score(y, p)),
            "f1_weighted": float(f1_score(y, p, average="weighted", zero_division=0)),
            "f1_macro": float(f1_score(y, p, average="macro", zero_division=0))}


def evaluate(y, prob, n_class, thr=0.5):
    """prob: (N,) positive-class probability if binary, else (N, K).
    thr: binary decision threshold (use val_threshold(); ignored for multi-class)."""
    fn = (lambda yy, pp: binary(yy, pp, thr)) if n_class == 2 else multiclass
    point = fn(y, prob)
    present = len(np.unique(y))
    rng, boot = np.random.default_rng(0), []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < present:      # every class the test set has, or AUROC is undefined
            continue
        boot.append(fn(y[i], prob[i]))
    ci = ({k: (float(np.percentile([b[k] for b in boot], 2.5)),
               float(np.percentile([b[k] for b in boot], 97.5))) for k in point}
          if boot else {k: None for k in point})
    pred = (prob >= thr).astype(int) if n_class == 2 else prob.argmax(1)
    conf = confusion_matrix(y, pred, labels=list(range(n_class))).tolist()
    return point, ci, conf


def selection_score(y, prob, n_class):
    """Validation criterion: AUROC for binary, balanced accuracy for multi-class."""
    if n_class == 2:
        return float(roc_auc_score(y, prob))
    return float(balanced_accuracy_score(y, prob.argmax(1)))
