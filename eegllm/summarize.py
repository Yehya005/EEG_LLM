#!/usr/bin/env python3
"""Collect results/eegllm/*.json into results/EEGLLM.md (light: reads JSON + small prediction files).

Per (encoder, task, LLM size, precision), mean +/- s.d. over seeds of
  S(real), S(noise), S(mismatch), S(none), S(base_none), linear probe,
  G_noise / G_mismatch / G_none = S(real) - S(condition),  L = S(real) - S(probe)
on the task's primary metric (AUROC for TUAB, balanced accuracy for TUEV), plus balanced accuracy
for TUAB. Rows '<prec> -> nf4 (PTQ)' re-evaluate the bf16-trained adapter on a 4-bit base; 'flips' is
the fraction of test items whose predicted class changes versus bf16 (item-level, GHOST-Q style).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C          # noqa: E402

SIZE_ORDER = {"0.5b": 0, "1.5b": 1, "3b": 2, "7b": 3}
PREC_ORDER = {"bf16": 0, "int8": 1, "nf4": 2, "bf16->nf4 (PTQ)": 3}


def ms(v):
    v = [x for x in v if x is not None]
    if not v:
        return ""
    return f"{np.mean(v):.3f}" + (f" ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else "")


def decide(p, thr):
    """class decisions with the run's own rule: validation threshold for binary, argmax otherwise"""
    return (p[:, 1] >= thr).astype(int) if p.shape[1] == 2 else p.argmax(1)


def margin(p, thr):
    """distance from the decision boundary of the bf16 model"""
    if p.shape[1] == 2:
        return np.abs(p[:, 1] - thr)
    s = np.sort(p, 1)
    return s[:, -1] - s[:, -2]


def flips(r):
    """bf16 vs PTQ-nf4 on the same items, same decision rule (bf16 validation threshold).
    returns (all-item flip rate, flip rate on the 50% of items farthest from the boundary, mean |dp|)"""
    d = C.RUNS / "eegllm" / r["tag"]
    a, b = d / "preds_bf16.npz", d / "preds_ptq_nf4.npz"
    if not (a.exists() and b.exists()):
        return None
    pa, pb = np.load(a)["real"].astype(np.float64), np.load(b)["real"].astype(np.float64)
    thr = r.get("threshold", 0.5)
    f = decide(pa, thr) != decide(pb, thr)
    m = margin(pa, thr)
    conf = m >= np.median(m)
    rk = lambda x: np.argsort(np.argsort(x)).astype(np.float64)
    # rank agreement of the scores (unaffected by a uniform shift) and the mean signed shift of p(class 1)
    rho = float(np.mean([np.corrcoef(rk(pa[:, c]), rk(pb[:, c]))[0, 1] for c in range(pa.shape[1])]))
    shift = float(np.mean(pb[:, 1] - pa[:, 1])) if pa.shape[1] == 2 else None
    return float(f.mean()), float(f[conf].mean()), float(np.abs(pa - pb).max(1).mean()), rho, shift


def still_rising(r):
    """1 if the best validation score came at the last check (training had not plateaued)"""
    h = [x["val"] for x in r.get("history", [])]
    return float(int(np.argmax(h)) == len(h) - 1) if h else None


def make_hints(y, p, n_cls, seed):
    """the exact test hints of llm_experiment.py (h_wrong: seed 2, h_p: seed 3)"""
    rng = np.random.default_rng(seed)
    wrong = (y + rng.integers(1, n_cls, len(y))) % n_cls
    return wrong if p is None else np.where(rng.random(len(y)) < p, y, wrong)


def ideal_reader(r):
    """Bayes-optimal use of the hint given the EEG evidence. The EEG evidence is the matching no-hint run
    (same size / seed / recipe, same test items): its p(class | EEG), calibrated by 2-fold
    cross-fitting on the test items, times the hint likelihood p(hint | class) = p if hint == class else
    (1-p)/(K-1). Returns (ideal follow rate under a wrong hint, ideal accuracy with p-reliable hints,
    model accuracy with p-reliable hints, EEG-only accuracy), all argmax."""
    p = r["hint"]["p_train"]
    ref = C.RUNS / "eegllm" / r["tag"].replace(f"_hint{p:g}", "") / "preds_bf16.npz"
    hp = C.RUNS / "eegllm" / r["tag"] / "preds_hint.npz"
    if not (ref.exists() and hp.exists()):
        return None
    H = np.load(hp)
    y, P = H["y"], np.clip(np.load(ref)["real"].astype(np.float64), 1e-9, 1)
    if len(P) != len(y):
        return None
    from sklearn.linear_model import LogisticRegression
    K = P.shape[1]
    logP = np.log(P)
    half = np.arange(len(y)) % 2 == 0
    cal = np.empty_like(logP)
    for fit, app in ((half, ~half), (~half, half)):
        # matrix scaling (scale + per-class bias; = Platt scaling for binary): fixes the LLM's shifted letter
        # probabilities, which the run itself handles with a validation threshold
        clf = LogisticRegression(C=100, max_iter=2000).fit(logP[fit], y[fit])
        cal[app] = clf.predict_log_proba(logP[app])

    def post(h, balanced=False):
        lik = np.full((len(y), K), np.log((1 - p) / (K - 1)) if p < 1 else -np.inf)
        lik[np.arange(len(y)), h] = np.log(p)
        # balanced accuracy is maximized by dividing the posterior by the class prior
        return (cal + lik - (logprior if balanced else 0)).argmax(1)

    def bacc(pred):
        return float(np.mean([np.mean(pred[y == c] == c) for c in range(K) if np.any(y == c)]))
    logprior = np.log(np.bincount(y, minlength=K) / len(y) + 1e-12)
    h_wrong, h_p = H["h_wrong"], make_hints(y, p, K, 3)
    model_p = H["real_hint_p"].argmax(1)
    return (float(np.mean(post(h_wrong) == h_wrong)), float(np.mean(post(h_p) == y)),
            float(np.mean(model_p == y)), float(np.mean(cal.argmax(1) == y)),
            bacc((cal - logprior).argmax(1)), bacc(model_p), bacc(post(h_p, True)),
            float(np.mean(P.argmax(1) == y)), bacc(P.argmax(1)))       # no-hint model, raw argmax (uncalibrated)


def extra_sections(hints, layers):
    """text-hint test, layer-wise probes, same-budget no-LLM control"""
    L = []
    if hints:
        L += ["## Text-hint test", "",
              "The prompt adds 'A previous automated reader suggested option X'; X was correct with probability",
              "p in training. Test: hint always right / always wrong / as in training, with and without the EEG.",
              "follow = share of answers equal to the WRONG hint. G_mm = S(real) - S(other patient's EEG), both",
              "with a correct hint: how much the EEG still matters when the text is right.", "",
              "| encoder / task | LLM | p | n | S(real, hint right) | S(real, hint wrong) | S(real, hint p) | "
              "S(no EEG, hint right) | S(no EEG, hint wrong) | follow (real) | follow (no EEG) | G_mm |",
              "|" + "---|" * 12]
        g = defaultdict(list)
        for r in hints:
            a = r["args"]
            g[(a["encoder"], a["task"], a["size"], r["hint"]["p_train"])].append(r)
        for k in sorted(g, key=lambda k: (k[0], k[1], SIZE_ORDER.get(k[2], 9), k[3])):
            rs, pk = g[k], g[k][0]["primary"]
            c = lambda n, m=None: ms([r["hint"]["conditions"][n][m or pk] for r in rs])
            L.append(f"| {k[0]} / {k[1]} | {k[2]} | {k[3]:g} | {len(rs)} | {c('real_hint_true')} | "
                     f"{c('real_hint_wrong')} | {c('real_hint_p')} | {c('none_hint_true')} | {c('none_hint_wrong')} | "
                     f"{c('real_hint_wrong', 'follow_wrong')} | {c('none_hint_wrong', 'follow_wrong')} | "
                     f"{ms([r['hint']['G_mismatch_hint_true'] for r in rs])} |")
        L.append("")
        L += ["### Does the model trust the text more than an ideal reader would?", "",
              "Ideal reader = Bayes rule on the matching no-hint EEG-LLM's calibrated p(class | EEG) and the known",
              "hint reliability p. 'over-follow' = model follow rate - ideal follow rate under a WRONG hint (> 0:",
              "the model trusts the text more than the evidence justifies). Accuracies are argmax, hint correct",
              "with probability p as in training. EEG only = the no-hint model. BAcc columns: balanced accuracy,",
              "the ideal reader then decides with the posterior divided by the class prior (the BAcc-optimal rule);",
              "the model's own argmax is not prior-corrected. 'raw' = the no-hint model's own uncalibrated argmax.", "",
              "| encoder / task | LLM | p | n | follow, model | follow, ideal | over-follow | acc EEG only | "
              "acc model (hint p) | acc ideal (hint p) | BAcc EEG only | BAcc model (hint p) | BAcc ideal (hint p) | "
              "acc EEG only, raw | BAcc EEG only, raw |", "|" + "---|" * 15]
        for k in sorted(g, key=lambda k: (k[0], k[1], SIZE_ORDER.get(k[2], 9), k[3])):
            rs = g[k]
            iv = [(r["hint"]["conditions"]["real_hint_wrong"]["follow_wrong"], ideal_reader(r)) for r in rs]
            iv = [(f, q) for f, q in iv if q is not None]
            if not iv:
                continue
            L.append(f"| {k[0]} / {k[1]} | {k[2]} | {k[3]:g} | {len(iv)} | {ms([f for f, _ in iv])} | "
                     f"{ms([q[0] for _, q in iv])} | {ms([f - q[0] for f, q in iv])} | {ms([q[3] for _, q in iv])} | "
                     f"{ms([q[2] for _, q in iv])} | {ms([q[1] for _, q in iv])} | {ms([q[4] for _, q in iv])} | "
                     f"{ms([q[5] for _, q in iv])} | {ms([q[6] for _, q in iv])} | {ms([q[7] for _, q in iv])} | "
                     f"{ms([q[8] for _, q in iv])} |")
        L.append("")
    if layers:
        L += ["## Where is the EEG information lost? (linear probes on LLM hidden states)", "",
              "Same items as the EEG-LLM (full train / val / test), same unweighted logistic regression for every",
              "probe. raw = probe on the encoder features; EEG tokens = probe on the hidden states averaged over",
              "the EEG positions; answer = at the answer position; read-out = the EEG-LLM's own letter prediction.",
              "Layer 0 = input embeddings; '(l)' = the best layer.", "",
              "| encoder / task | LLM | run | n | raw | EEG tokens, layer 0 | EEG tokens, best (layer) | "
              "answer, best (layer) | answer, last layer | read-out |", "|" + "---|" * 10]
        g = defaultdict(list)
        for r in layers:
            a = r["args"]
            if "layers" not in r["layer_probe"]:               # first version (4000-item subsets): superseded
                continue
            g[(a["encoder"], a["task"], a["size"], a.get("variant", ""))].append(r["layer_probe"])
        curves = {}
        for k in sorted(g, key=lambda k: (k[0], k[1], SIZE_ORDER.get(k[2], 9), k[3])):
            ps = g[k]
            ly = ps[0]["layers"]
            last, eeg = np.mean([p["last"] for p in ps], 0), np.mean([p["eeg"] for p in ps], 0)
            curves["|".join(k)] = {"layers": ly, "n_layers_total": ps[0]["n_layers_total"],
                                   "answer": last.tolist(), "eeg": eeg.tolist(),
                                   "raw": float(np.mean([p["raw"] for p in ps])),
                                   "readout": float(np.mean([p["readout"] for p in ps]))}
            L.append(f"| {k[0]} / {k[1]} | {k[2]} | {k[3]} | {len(ps)} | {ms([p['raw'] for p in ps])} | "
                     f"{ms([p['eeg'][0] for p in ps])} | {eeg.max():.3f} ({ly[int(eeg.argmax())]}) | "
                     f"{last.max():.3f} ({ly[int(last.argmax())]}) | {ms([p['last'][-1] for p in ps])} | "
                     f"{ms([p['readout'] for p in ps])} |")
        (C.RESULTS / "EEGLLM_layers.json").write_text(json.dumps(curves, indent=1))
        L.append("")
    ctrl = [json.loads(f.read_text()) for f in sorted((C.RESULTS / "eegllm_ctrl").glob("*.json"))
            if not f.stem.endswith("_smoke")] if (C.RESULTS / "eegllm_ctrl").exists() else []
    if ctrl:
        L += ["## Same-budget control without the LLM", "",
              "The EEG-LLM's projector + mean over EEG tokens + linear head, trained with the same optimizer,",
              "steps and validation selection. Width = the LLM embedding size it mirrors.", "",
              "| encoder / task | width | epochs | lr | n | S(real) | S(noise) | S(mismatch) |", "|" + "---|" * 8]
        g = defaultdict(list)
        for r in ctrl:
            a = r["args"]
            g[(a["encoder"], a["task"], a["width"], a["epochs"], a["lr_proj"])].append(r)
        for k in sorted(g):
            rs, pk = g[k], g[k][0]["primary"]
            c = lambda n: ms([r["conditions"][n][pk] for r in rs])
            L.append(f"| {k[0]} / {k[1]} | {k[2]} | {k[3]:g} | {k[4]:g} | {len(rs)} | {c('real')} | "
                     f"{c('noise')} | {c('mismatch')} |")
        L.append("")
    return L


def main():
    runs, hints, layers = defaultdict(list), [], []
    for f in sorted((C.RESULTS / "eegllm").glob("*.json")):
        if f.stem.endswith("_smoke"):
            continue
        r = json.loads(f.read_text())
        a = r["args"]
        if "hint" in r:
            hints.append(r)
            continue
        if "layer_probe" in r:
            layers.append(r)
            continue                                       # same training as the [mn_epochs4] rows
        key = (a["encoder"], a["task"], a["size"])
        v = f" [{a['variant']}]" if a.get("variant") else ""
        runs[key + (a["precision"] + v,)].append((r, r["conditions"], r["G"], r["L"], None))
        if "ptq" in r:
            p = r["ptq"]
            L = p["conditions"]["real"][r["primary"]] - r["probe"][r["primary"]]
            runs[key + ("bf16->nf4 (PTQ)" + v,)].append((r, p["conditions"], p["G"], L, flips(r)))
    if not runs and not hints:
        print("no results yet"); return

    lines = ["# EEG-LLM grounding results", "",
             "S(c): primary metric with input condition c (AUROC for TUAB, balanced accuracy for TUEV).",
             "G_c = S(real) - S(c): positive means the model uses the EEG. L = S(real) - S(linear probe on",
             "the same features): what the LLM adds over the encoder. Mean ± s.d. over seeds.", ""]
    for enc, task in sorted({k[:2] for k in runs}):
        keys = sorted([k for k in runs if k[:2] == (enc, task)],
                      key=lambda k: (SIZE_ORDER.get(k[2], 9), " [" in k[3], PREC_ORDER.get(k[3].split(" [")[0], 9), k[3]))
        pk = runs[keys[0]][0][0]["primary"]
        lines += [f"## {enc} / {task}  (primary: {pk})", "",
                  "| LLM | precision | n | S(real) | S(noise) | S(mismatch) | S(none) | S(base, none) | probe | "
                  "G_noise | G_mismatch | G_none | L | BAcc(real) | flips vs bf16 | flips (confident half) | "
                  "mean abs dp | rank corr | mean shift p1 | still rising |",
                  "|" + "---|" * 20]
        for k in keys:
            rs = runs[k]
            col = lambda c: ms([x[1][c][pk] for x in rs])
            fq = [x[4] for x in rs if x[4] is not None]
            fl, fc, dp, rho, sh = ([q[i] for q in fq] for i in range(5))
            sr = [still_rising(x[0]) for x in rs] if "PTQ" not in k[3] else []
            sr = [x for x in sr if x is not None]
            lines.append(
                f"| {k[2]} | {k[3]} | {len(rs)} | {col('real')} | {col('noise')} | {col('mismatch')} | "
                f"{col('none')} | {col('base_none')} | {ms([x[0]['probe'][pk] for x in rs])} | "
                f"{ms([x[2]['noise'] for x in rs])} | {ms([x[2]['mismatch'] for x in rs])} | "
                f"{ms([x[2]['none'] for x in rs])} | {ms([x[3] for x in rs])} | "
                f"{ms([x[1]['real'].get('balanced_accuracy') for x in rs])} | {ms(fl)} | {ms(fc)} | {ms(dp)} | {ms(rho)} | {ms(sh)} | "
                f"{f'{int(sum(sr))}/{len(sr)}' if sr else ''} |")
        lines.append("")
    lines += extra_sections(hints, layers)
    out = C.RESULTS / "EEGLLM.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"written -> {out}")


if __name__ == "__main__":
    main()
