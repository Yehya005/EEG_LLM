#!/usr/bin/env python3
"""Build the comparison table from every result JSON.

    python make_table.py

Sources
  * results/probe/*.json          our frozen linear probes (DiffEEG V1 / V2, ...)
  * results/finetune/*.json       our fine-tuning runs; seeds averaged (mean +/- sd)
  * <Diff-EEG-V2 repo>/benchmarking2/results/probe_*.json
                                  Abdulkader's published probes for EEGDM, BIOT, LaBraM,
                                  CBraMod, EEGMamba (and his DiffEEG V1 run). data.get_splits
                                  reproduces his splits, so these share our test sets.
Writes results/TABLE.md and results/table.csv.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict

import numpy as np

import config as C

DATASETS = ["tusz", "tuab5s", "siena", "bonn", "tuev"]
PRIMARY = {"tuev": "balanced_accuracy"}          # everything else: roc_auc
LABEL = {"diffeeg": "DiffEEG V1 (AH run)", "eegdm": "EEGDM", "biot": "BIOT", "labram": "LaBraM",
         "cbramod": "CBraMod", "eegmamba": "EEGMamba",
         "diffeeg_noised": "DiffEEG V1, noised input (AH run)",
         "diffeeg_v1": "DiffEEG V1", "diffeeg_v2": "DiffEEG V2",
         "diffeeg_v1_rand": "DiffEEG V1 (random init)", "diffeeg_v2_rand": "DiffEEG V2 (random init)"}


def primary(ds):
    return PRIMARY.get(ds, "roc_auc")


def collect():
    rows = defaultdict(lambda: defaultdict(list))   # (method, model) -> dataset -> [metrics dicts]

    ah = C.V2_REPO / "benchmarking2" / "results"
    for f in sorted(ah.glob("probe_*.json")):
        d = json.loads(f.read_text())
        ds = d["task"].split()[0]
        for m, r in d["results"].items():
            key = ("Frozen linear probe", LABEL.get(m, m))
            if not rows[key][ds]:                       # same run appears in several files
                rows[key][ds].append(r["metrics"])

    for f in sorted((C.RESULTS / "probe").glob("*.json")):
        r = json.loads(f.read_text())
        if r.get("train_frac", 1) < 1:                  # label-efficiency runs: own table
            continue
        rows[("Frozen linear probe", LABEL.get(r["model"], r["model"]))][r["dataset"]].append(r["metrics"])

    for f in sorted((C.RESULTS / "finetune").glob("*.json")):
        if f.stem.endswith("_smoke"):
            continue
        if not f.stem.endswith("_r2") and f.with_name(f.stem + "_r2.json").exists():
            continue                               # round-1 run superseded by recipe 2
        r = json.loads(f.read_text())
        if r.get("train_frac", 1) < 1:                  # label-efficiency runs: own table
            continue
        model = r["model"] + ("_rand" if r.get("random_init") else "")
        method = f"Fine-tune: {r['tune']}" + (f" + SSL {r['ssl']}" if r["ssl"] != "none" else "")
        if r.get("probe_t") and r["probe_t"] != C.PROBE_T:
            method += f" (t={','.join(map(str, r['probe_t']))})"
        if r.get("lr_backbone_custom"):
            method += f" (backbone lr {r['lr_backbone']:g})"
        if r.get("llrd"):
            method += f" + LLRD {r['llrd']:g}"
        if r.get("lpft_epochs"):
            method += " + LP-FT"
        rows[(method, LABEL.get(model, model))][r["dataset"]].append(r["metrics"])
    return rows


def cell(ms, key):
    vals = [m[key] for m in ms if key in m]
    if not vals:
        return "", None
    mu = float(np.mean(vals))
    if len(vals) == 1:
        return f"{mu:.3f}", mu
    return f"{mu:.3f} ± {np.std(vals, ddof=1):.3f} (n={len(vals)})", mu


# ---------------------------------------------------------------- Table IX (paper)
IX_ROWS = [  # (group, key, label)
    ("Task-specific (trained from scratch)", "eegnet", "EEGNet"),
    ("Task-specific (trained from scratch)", "conformer", "EEGConformer"),
    ("Task-specific (trained from scratch)", "sttransformer", "ST-Transformer"),
    ("Task-specific (trained from scratch)", "sparcnet", "SPaRCNet"),
    ("Task-specific (trained from scratch)", "contrawr", "ContraWR"),
    ("Task-specific (trained from scratch)", "cnntransformer", "CNN-Transformer"),
    ("Task-specific (trained from scratch)", "ffcl", "FFCL"),
    ("Foundation models (fine-tuned from released weights)", "biot", "BIOT"),
    ("Foundation models (fine-tuned from released weights)", "labram", "LaBraM-Base"),
    ("Foundation models (fine-tuned from released weights)", "cbramod", "CBraMod"),
    ("Foundation models (fine-tuned from released weights)", "reve", "REVE-Base"),
    ("Ours", "diffeeg_v2", "DiffEEG V2"),
]
IX_COLS = [("tuab5s", "balanced_accuracy", "TUAB Bal.Acc"), ("tuab5s", "roc_auc", "TUAB ROC-AUC"),
           ("tuab5s", "pr_auc", "TUAB AUC-PR"), ("tuev", "balanced_accuracy", "TUEV Bal.Acc"),
           ("tuev", "cohen_kappa", "TUEV kappa")]
DIFFEEG_PARAMS_M = 40.7


def _load(pattern):
    out = []
    for f in sorted(pattern):
        if f.stem.endswith(("_smoke", "_nocw")):     # smoke tests and loss ablations
            continue
        out.append(json.loads(f.read_text()))
    return out


def collect_ix(variant="paper"):
    """{model: {dataset: [metrics per seed]}}, params, and which DiffEEG arm was used.
    variant 'paper': DiffEEG arm chosen on validation among the paper-recipe arms (backbone lr 1e-6).
    variant 'gentle': same, but the gentle arms (backbone lr 1e-5, incl. LLRD / LP-FT / SSL) are
    candidates too. Random-init controls, lr 1e-4 and label-fraction runs are never candidates."""
    runs = defaultdict(lambda: defaultdict(list))
    params = {}
    for r in _load((C.RESULTS / "baselines").glob("*.json")):
        runs[r["model"]][r["dataset"]].append(r["metrics"])
        params[r["model"]] = r.get("params_backbone", r["params"]) / 1e6

    # DiffEEG: recipe-2 runs only; pick the arm with the best MEAN VALIDATION score per dataset
    arms = defaultdict(list)
    for f in (C.RESULTS / "finetune").glob("diffeeg_v2_*_r2.json"):
        r = json.loads(f.read_text())
        if r.get("random_init") or r.get("train_frac", 1) < 1:
            continue
        gentle = r.get("lr_backbone_custom") and abs(r.get("lr_backbone", 0) - 1e-5) < 1e-12
        if r.get("lr_backbone_custom") and not (variant == "gentle" and gentle):
            continue
        arms[(r["dataset"], _tech_label(r))].append(r)
    chosen = {}
    for ds in {k[0] for k in arms}:
        cands = {k: v for k, v in arms.items() if k[0] == ds}
        key = max(cands, key=lambda k: np.mean([r["best_val"] for r in cands[k]]))
        chosen[ds] = key[1]
        runs["diffeeg_v2"][ds] = [r["metrics"] for r in cands[key]]
    params["diffeeg_v2"] = DIFFEEG_PARAMS_M
    return runs, params, chosen


def _ix_cell(ms, key):
    vals = [m[key] for m in ms if m and key in m]
    if not vals:
        return None, None
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else None)


def table_ix(variant="paper"):
    runs, params, chosen = collect_ix(variant)
    suffix = "" if variant == "paper" else f"_{variant}"
    cells = {k: [_ix_cell(runs[k][ds], m) for ds, m, _ in IX_COLS] for _, k, _ in IX_ROWS}
    best = [max((cells[k][j][0] for _, k, _ in IX_ROWS if cells[k][j][0] is not None), default=None)
            for j in range(len(IX_COLS))]
    nseed = {k: max((len(runs[k][ds]) for ds in ("tuab5s", "tuev")), default=0) for _, k, _ in IX_ROWS}

    def fmt(mu, sd, j, tex):
        if mu is None:
            return "--" if tex else "–"
        s = f"{mu:.3f}" + (f" $\\pm$ {sd:.3f}" if tex and sd is not None else (f" ± {sd:.3f}" if sd is not None else ""))
        if best[j] is not None and abs(mu - best[j]) < 1e-12:
            s = f"\\textbf{{{s}}}" if tex else f"**{s}**"
        return s

    md = ["# Table IX (re-run on identical splits)" + ("" if variant == "paper" else
          " -- DiffEEG arm chosen on validation among paper-recipe AND gentle (lr 1e-5) arms"), "",
          "Every model trained/fine-tuned by us on the same TUAB (5 s) and TUEV (6-class, BIOT protocol) "
          "windows and splits, selected on validation, mean ± sd over seeds. Balanced accuracy for TUAB "
          "uses a decision threshold chosen on validation.",
          f"DiffEEG arm chosen on validation: {chosen or '(no recipe-2 runs yet)'}", "",
          "| Model | Params (M) | seeds | " + " | ".join(c[2] for c in IX_COLS) + " |",
          "|---|---|---|" + "---|" * len(IX_COLS)]
    tex = [r"\begin{table*}[t]", r"\centering",
           r"\caption{Comparison on TUAB (abnormality) and TUEV (six-class events). All models are "
           r"trained or fine-tuned by us on identical windows and patient-disjoint splits, selected on "
           r"validation; mean $\pm$ s.d. over seeds. Task-specific models are trained from scratch; "
           r"foundation models are fine-tuned from their released weights with their authors' "
           r"published recipes.}",
           r"\label{tab:sota}", r"\begin{tabular}{lccccc|cc}", r"\toprule",
           r"Model & Params (M) & Seeds & \multicolumn{3}{c|}{TUAB} & \multicolumn{2}{c}{TUEV} \\",
           r" & & & Bal.\ Acc & ROC-AUC & AUC-PR & Bal.\ Acc & $\kappa$ \\", r"\midrule"]
    group = None
    for g, k, label in IX_ROWS:
        if g != group:
            md.append(f"| *{g}* | | |" + " |" * len(IX_COLS))
            if group is not None:
                tex.append(r"\midrule")
            tex.append(rf"\multicolumn{{8}}{{l}}{{\textit{{{g}}}}} \\")
            group = g
        p = (f"{params[k]:.2f}" if params[k] >= 0.1 else f"{params[k]:.3f}") if k in params else "–"
        md.append(f"| {label} | {p} | {nseed[k]} | " +
                  " | ".join(fmt(mu, sd, j, False) for j, (mu, sd) in enumerate(cells[k])) + " |")
        tex.append(f"{label} & {p if k in params else '--'} & {nseed[k]} & " +
                   " & ".join(fmt(mu, sd, j, True) for j, (mu, sd) in enumerate(cells[k])) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (C.RESULTS / f"TABLE_IX{suffix}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (C.RESULTS / f"table_ix{suffix}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nwritten -> {C.RESULTS / f'TABLE_IX{suffix}.md'}, {C.RESULTS / f'table_ix{suffix}.tex'}")


# ---------------------------------------------------------------- additional datasets
EXTRA_COLS = [("mumtaz_matched", "balanced_accuracy", "Mumtaz Bal.Acc"),
              ("mumtaz_matched", "roc_auc", "Mumtaz ROC-AUC"),
              ("eegmmidb", "balanced_accuracy", "MMIDB Bal.Acc"), ("eegmmidb", "roc_auc", "MMIDB ROC-AUC")]
EXTRA_NAMES = {"tusz": "TUSZ", "mumtaz": "Mumtaz2016", "mumtaz_matched": "Mumtaz2016",
               "eegmmidb": "EEGMMIDB", "parkinson": "Parkinson", "tuep": "TUEP"}


def table_extra(variant="paper"):
    """Companion to Table IX: the same 12 models on the additional datasets (same protocol)."""
    runs, params, chosen = collect_ix(variant)
    dss = sorted({c[0] for c in EXTRA_COLS}, key=[c[0] for c in EXTRA_COLS].index)
    if not any(runs[k][ds] for _, k, _ in IX_ROWS for ds in dss):
        return
    suffix = "" if variant == "paper" else f"_{variant}"
    cells = {k: [_ix_cell(runs[k][ds], m) for ds, m, _ in EXTRA_COLS] for _, k, _ in IX_ROWS}
    best = [max((cells[k][j][0] for _, k, _ in IX_ROWS if cells[k][j][0] is not None), default=None)
            for j in range(len(EXTRA_COLS))]

    def fmt(mu, sd, j, tex):
        if mu is None:
            return "--" if tex else "–"
        s = (f"{mu:.3f}" if not tex else f"${mu:.3f}") + (
            (f"\\pm{sd:.3f}$" if tex else f" ± {sd:.3f}") if sd is not None else ("$" if tex else ""))
        if best[j] is not None and abs(mu - best[j]) < 5e-4:
            s = s.replace(f"{mu:.3f}", f"\\mathbf{{{mu:.3f}}}") if tex else f"**{s}**"
        return s

    md = [f"# Table IX-b: additional datasets{'' if variant == 'paper' else ' (' + variant + ' DiffEEG arms)'}", "",
          "Same 12 models, recipes, selection and seeds as Table IX. "
          f"DiffEEG arm chosen on validation: { {d: chosen.get(d) for d in dss} }", "",
          "| Model | seeds | " + " | ".join(c[2] for c in EXTRA_COLS) + " |",
          "|---|---|" + "---|" * len(EXTRA_COLS)]
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{{EXTRA_NAMES.get(d, d)}}}" for d in dss)
    tex = [r"\begin{table*}[!t]", r"\centering", r"\scriptsize",
           r"\begin{tabular}{@{}l" + "c" * len(EXTRA_COLS) + "@{}}", r"\toprule",
           "Model & " + head + r" \\",
           " & " + " & ".join(c[2].split(" ", 1)[1] for c in EXTRA_COLS) + r" \\", r"\midrule"]
    group = None
    for g, k, label in IX_ROWS:
        if g != group:
            md.append(f"| *{g}* | |" + " |" * len(EXTRA_COLS))
            if group is not None:
                tex.append(r"\midrule")
            tex.append(rf"\multicolumn{{{len(EXTRA_COLS) + 1}}}{{@{{}}l}}{{\emph{{{g}}}}} \\")
            group = g
        n = max((len(runs[k][ds]) for ds in dss), default=0)
        md.append(f"| {label} | {n} | " + " | ".join(fmt(mu, sd, j, False) for j, (mu, sd) in enumerate(cells[k])) + " |")
        tex.append(f"{label} & " + " & ".join(fmt(mu, sd, j, True) for j, (mu, sd) in enumerate(cells[k])) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (C.RESULTS / f"TABLE_IX_extra{suffix}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (C.RESULTS / f"table_ix_extra{suffix}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nwritten -> {C.RESULTS / f'TABLE_IX_extra{suffix}.md'}")


# ---------------------------------------------------------------- pretraining ablation
ABL_COLS = [("tuab5s", "roc_auc", "TUAB ROC-AUC"), ("tuab5s", "pr_auc", "TUAB AUC-PR"),
            ("tuab5s", "balanced_accuracy", "TUAB Bal.Acc"),
            ("tuev", "balanced_accuracy", "TUEV Bal.Acc"), ("tuev", "cohen_kappa", "TUEV kappa"),
            ("siena", "roc_auc", "Siena ROC-AUC"), ("siena", "pr_auc", "Siena AUC-PR")]


def ablation():
    """Pretrained vs randomly initialised DiffEEG V2 encoder (same architecture), at three levels:
    frozen linear probe, full fine-tune with the paper recipe (backbone lr 0.01 x head), and full
    fine-tune with a trainable backbone (custom lr) that gives the random encoder a fair chance."""
    runs = defaultdict(lambda: defaultdict(list))        # (level, init) -> ds -> [metrics]
    for ds in {c[0] for c in ABL_COLS}:
        for model, init in (("diffeeg_v2", "pretrained"), ("diffeeg_v2_rand", "random")):
            f = C.RESULTS / "probe" / f"{ds}_{model}.json"
            if f.exists():
                runs[("Frozen linear probe", init)][ds].append(json.loads(f.read_text())["metrics"])
    for f in (C.RESULTS / "finetune").glob("diffeeg_v2*_full_ssl-none*_r2.json"):
        r = json.loads(f.read_text())
        if r.get("train_frac", 1) < 1 or r.get("llrd") or r.get("lpft_epochs"):
            continue
        level = (f"Full fine-tune, backbone lr {r['lr_backbone']:g}" if r.get("lr_backbone_custom")
                 else "Full fine-tune, paper recipe (backbone lr 1e-06)")
        runs[(level, "random" if r.get("random_init") else "pretrained")][r["dataset"]].append(r["metrics"])

    def fmt(ms, key):
        v = [m[key] for m in ms if key in m]
        if not v:
            return "", None
        mu = float(np.mean(v))
        return (f"{mu:.3f}" if len(v) == 1 else f"{mu:.3f} ± {np.std(v, ddof=1):.3f}") + f" (n={len(v)})", mu

    head = "| Level | Encoder | " + " | ".join(c[2] for c in ABL_COLS) + " |"
    lines = ["# Pretraining ablation: DiffEEG V2 pretrained vs random-init encoder", "",
             "Same architecture, data, splits and recipe; only the encoder's initial weights differ.",
             "Delta = pretrained - random (positive means pretraining helps).", "",
             head, "|" + "---|" * (len(ABL_COLS) + 2)]
    for level in sorted({k[0] for k in runs}, key=lambda s: (not s.startswith("Frozen"), "paper" not in s, s)):
        mus = {}
        for init in ("pretrained", "random"):
            cells = [fmt(runs[(level, init)][ds], key) for ds, key, _ in ABL_COLS]
            mus[init] = [c[1] for c in cells]
            lines.append(f"| {level} | {init} | " + " | ".join(c[0] for c in cells) + " |")
        delta = [f"{p - q:+.3f}" if p is not None and q is not None else ""
                 for p, q in zip(mus["pretrained"], mus["random"])]
        lines.append(f"| {level} | **Delta** | " + " | ".join(delta) + " |")
    (C.RESULTS / "ABLATION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten -> {C.RESULTS / 'ABLATION.md'}")


# ---------------------------------------------------------------- label efficiency
EFF_COLS = [("tuab5s", "roc_auc", "TUAB ROC-AUC"), ("tuab5s", "pr_auc", "TUAB AUC-PR"),
            ("tuev", "balanced_accuracy", "TUEV Bal.Acc"), ("tuev", "cohen_kappa", "TUEV kappa")]


def label_efficiency():
    """Pretrained vs random-init DiffEEG V2 with 1/5/10/100 % of the training labels: frozen
    linear probe, and full fine-tune with a trainable backbone (lr 1e-4)."""
    runs = defaultdict(lambda: defaultdict(list))        # (frac, method, init) -> ds -> [metrics]
    for f in (C.RESULTS / "probe").glob("*.json"):
        r = json.loads(f.read_text())
        if r["model"] in ("diffeeg_v2", "diffeeg_v2_rand"):
            init = "random" if r["model"].endswith("_rand") else "pretrained"
            runs[(r.get("train_frac", 1.0), "Frozen probe", init)][r["dataset"]].append(r["metrics"])
    for f in (C.RESULTS / "finetune").glob("diffeeg_v2*_full_ssl-none_lrb0.0001*_r2.json"):
        r = json.loads(f.read_text())
        init = "random" if r.get("random_init") else "pretrained"
        runs[(r.get("train_frac", 1.0), "Fine-tune (lr 1e-4)", init)][r["dataset"]].append(r["metrics"])

    def cell(ms, key):
        v = [m[key] for m in ms if key in m]
        if not v:
            return "", None
        mu = float(np.mean(v))
        return (f"{mu:.3f}" if len(v) == 1 else f"{mu:.3f} ± {np.std(v, ddof=1):.3f}"), mu

    lines = ["# Label efficiency: DiffEEG V2 pretrained vs random-init encoder", "",
             "Class-stratified fraction of the training labels (subset drawn per seed); validation",
             "and test unchanged. Fine-tunes keep the full-data step budget and schedule.",
             "Delta = pretrained - random. Mean ± sd over seeds.", "",
             "| Labels | Method | Encoder | " + " | ".join(c[2] for c in EFF_COLS) + " |",
             "|" + "---|" * (len(EFF_COLS) + 3)]
    for frac in sorted({k[0] for k in runs}):
        for method in ("Frozen probe", "Fine-tune (lr 1e-4)"):
            mus = {}
            for init in ("pretrained", "random"):
                cells = [cell(runs[(frac, method, init)][ds], key) for ds, key, _ in EFF_COLS]
                mus[init] = [c[1] for c in cells]
                lines.append(f"| {frac:.0%} | {method} | {init} | " + " | ".join(c[0] for c in cells) + " |")
            delta = [f"**{p - q:+.3f}**" if p is not None and q is not None else ""
                     for p, q in zip(mus["pretrained"], mus["random"])]
            lines.append(f"| {frac:.0%} | {method} | Delta | " + " | ".join(delta) + " |")
    (C.RESULTS / "LABEL_EFFICIENCY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten -> {C.RESULTS / 'LABEL_EFFICIENCY.md'}")


# ---------------------------------------------------------------- fine-tuning techniques
TECH_COLS = [("tuab5s", "roc_auc", "TUAB ROC-AUC"), ("tuab5s", "pr_auc", "TUAB AUC-PR"),
             ("tuab5s", "balanced_accuracy", "TUAB Bal.Acc"),
             ("tuev", "balanced_accuracy", "TUEV Bal.Acc"), ("tuev", "cohen_kappa", "TUEV kappa")]


def _tech_label(r):
    lr = r.get("lr_backbone") or 1e-6
    parts = {"head": "Head only (frozen backbone)", "partial": "Partial", "partial2": "Partial (2 levels)",
             "full": "Full"}[r["tune"]]
    if r["tune"] != "head":
        parts += f", backbone lr {lr:.0e}".replace("e-0", "e-")
    if r.get("llrd"):
        parts += f" + layer-wise lr decay {r['llrd']:g}"
    if r.get("lpft_epochs"):
        parts += f" + LP-FT ({r['lpft_epochs']} head epochs)"
    if r["ssl"] != "none":
        parts += f" + SSL {r['ssl']}"
    if r.get("random_init"):
        parts += " [random init]"
    return parts


def techniques():
    """All full-label DiffEEG V2 adaptation arms side by side, against the frozen probe."""
    runs = defaultdict(lambda: defaultdict(list))
    for ds in {c[0] for c in TECH_COLS}:
        f = C.RESULTS / "probe" / f"{ds}_diffeeg_v2.json"
        if f.exists():
            runs["Frozen linear probe (reference)"][ds].append(json.loads(f.read_text())["metrics"])
    for f in (C.RESULTS / "finetune").glob("diffeeg_v2*_r2.json"):
        r = json.loads(f.read_text())
        if r.get("train_frac", 1) < 1 or r["dataset"] not in {c[0] for c in TECH_COLS}:
            continue
        runs[_tech_label(r)][r["dataset"]].append(r["metrics"])
    if len(runs) <= 1:
        return

    def order(label):     # reference, paper recipe, gentle, then strong / random-init controls
        lr = 1e-4 if "1e-4" in label else 1e-5 if "1e-5" in label else 1e-6
        return (label != "Frozen linear probe (reference)", "random" in label, lr == 1e-4,
                -1 if lr == 1e-6 else 0, "Full" in label, label)

    labels = sorted(runs, key=order)
    cells = {l: [_ix_cell(runs[l][ds], key) for ds, key, _ in TECH_COLS] for l in labels}
    best = [max((cells[l][j][0] for l in labels if cells[l][j][0] is not None), default=None)
            for j in range(len(TECH_COLS))]
    lines = ["# DiffEEG V2 fine-tuning techniques (all training labels)", "",
             "Same splits and protocol as Table IX; mean ± sd over seeds; best per column in bold.",
             "Paper recipe: backbone lr 1e-6. Gentle: 1e-5. Strong: 1e-4 (random init catches up there).", "",
             "| Method | n | " + " | ".join(c[2] for c in TECH_COLS) + " |",
             "|" + "---|" * (len(TECH_COLS) + 2)]
    for l in labels:
        n = max((len(runs[l][ds]) for ds, _, _ in TECH_COLS), default=0)
        row = []
        for j, (mu, sd) in enumerate(cells[l]):
            if mu is None:
                row.append(""); continue
            txt = f"{mu:.3f}" + (f" ± {sd:.3f}" if sd is not None else "")
            row.append(f"**{txt}**" if best[j] is not None and abs(mu - best[j]) < 5e-4 else txt)
        lines.append(f"| {l} | {n} | " + " | ".join(row) + " |")
    (C.RESULTS / "FINETUNE_TECHNIQUES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten -> {C.RESULTS / 'FINETUNE_TECHNIQUES.md'}")


def main():
    table_ix()
    table_ix("gentle")
    table_extra()
    table_extra("gentle")
    ablation()
    label_efficiency()
    techniques()
    rows = collect()
    order = sorted(rows, key=lambda k: (not k[0].startswith("Frozen"), k[0], k[1]))
    lines = ["# Comparison table", "",
             "Primary metric: AUROC for the binary datasets, balanced accuracy for TUEV (6-class).",
             "Best value per column in bold. Fine-tune rows are mean ± sd over seeds.", ""]

    for title, keyf in [("Primary metric", primary), ("Macro F1", lambda ds: "f1_macro")]:
        best = {}
        for ds in DATASETS:
            vals = [cell(rows[k][ds], keyf(ds))[1] for k in order]
            vals = [v for v in vals if v is not None]
            best[ds] = max(vals) if vals else None
        lines += [f"## {title}", "",
                  "| Method | Model | " + " | ".join(DATASETS) + " |",
                  "|---|---|" + "---|" * len(DATASETS)]
        for k in order:
            cells = []
            for ds in DATASETS:
                txt, mu = cell(rows[k][ds], keyf(ds))
                cells.append(f"**{txt}**" if mu is not None and mu == best[ds] else txt)
            lines.append(f"| {k[0]} | {k[1]} | " + " | ".join(cells) + " |")
        lines.append("")

    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / "TABLE.md").write_text("\n".join(lines), encoding="utf-8")
    with open(C.RESULTS / "table.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["method", "model", "dataset", "metric", "mean", "sd", "n_runs"])
        for k in order:
            for ds in DATASETS:
                for metric in sorted({m for ms in rows[k][ds] for m in ms}):
                    vals = [m[metric] for m in rows[k][ds] if metric in m]
                    w.writerow([k[0], k[1], ds, metric, f"{np.mean(vals):.4f}",
                                f"{np.std(vals, ddof=1):.4f}" if len(vals) > 1 else "", len(vals)])
    print("\n".join(lines))
    print(f"\nwritten -> {C.RESULTS / 'TABLE.md'}, {C.RESULTS / 'table.csv'}")


if __name__ == "__main__":
    main()
