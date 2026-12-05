#!/usr/bin/env python3
"""Does an encoder-based EEG-LLM read the EEG?  One configuration per run:

    python eegllm/llm_experiment.py --encoder diffeeg_v2 --task tuab5s --size 1.5b --precision bf16 --seed 0

Pipeline (survey, Sec. 2.3):  z = f(x) [frozen, cached]  ->  h = g(z) [projector, trained]
                              ->  y ~ p(. | h, q) [Qwen2.5-Instruct + LoRA, trained]
The prompt is a fixed multiple-choice question; the answer is the option letter, scored from the
next-token logits restricted to the option letters (no free generation, no teacher forcing).

Evaluation conditions on the same test items (survey, Sec. 2.4):
    real      the item's own EEG
    noise     encoder features of Gaussian-noise input with the data's per-channel statistics
    mismatch  another test item's real EEG (derangement)
    none      EEG tokens removed, prompt unchanged
    base_none untrained base LLM (adapter off), no EEG          -> text-only prior / leakage
Grounding gaps G_c = S(real) - S(c); LLM contribution L = S(real) - S(linear probe), with the
probe trained on the same features, subset and (unweighted) objective.
Optional --ptq nf4: reload the trained adapter on a 4-bit base (post-training quantization) and
re-evaluate, saving item-level predictions for flip analysis.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C                      # noqa: E402
import metrics as M                     # noqa: E402
from guard import require_job           # noqa: E402

LLM_DIR = C.WEIGHTS / "llm"
SIZES = {"0.5b": "Qwen2.5-0.5B-Instruct", "1.5b": "Qwen2.5-1.5B-Instruct",
         "3b": "Qwen2.5-3B-Instruct", "7b": "Qwen2.5-7B-Instruct",
         # second LLM families (same pipeline): Llama 3.2 (gated on HF) and SmolLM2 (open)
         "llama1b": "Llama-3.2-1B-Instruct", "llama3b": "Llama-3.2-3B-Instruct",
         "smol1.7b": "SmolLM2-1.7B-Instruct"}
BIG = {"3b", "7b", "llama3b"}                              # gradient checkpointing in bf16
TASKS = {
    "tuab5s": dict(question="Is this EEG segment normal or abnormal?",
                   options=["normal", "abnormal"]),
    "tuev": dict(question="Which type of event does this EEG segment contain?",
                 options=["spike or sharp wave", "generalized periodic epileptiform discharge",
                          "periodic lateralized epileptiform discharge", "eye movement",
                          "artifact", "background activity"]),
}
LETTERS = "ABCDEF"
CAPS = {"train": 20_000, "val": 4_000, "test": 10_000}     # same subsets for every run (seed 0)
CONDITIONS = ["real", "noise", "mismatch", "none", "base_none"]


# ---------------------------------------------------------------- data
def load_split(encoder, task, split, cap, smoke):
    d = np.load(C.FEATURES / f"{encoder}_{task}_{split}{'_smoke' if smoke else ''}.npz")
    X, y = d["X"].astype(np.float32), d["y"].astype(np.int64)
    if cap and len(y) > cap:                               # natural class distribution kept
        keep = np.sort(np.random.default_rng(0).choice(len(y), cap, replace=False))
        X, y = X[keep], y[keep]
    return X, y


def to_tokens(X, encoder):
    """DiffEEG embedding = 5 diffusion timesteps x 960 (pooled encoder levels) -> 5 EEG tokens."""
    if encoder.startswith("diffeeg"):
        return X.reshape(len(X), 5, -1)
    raise ValueError(encoder)


class Projector(nn.Module):
    """g: per-token 2-layer MLP into the LLM embedding space + learned token positions."""

    def __init__(self, n_tok, d_in, d_llm):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d_in, d_llm), nn.GELU(), nn.Linear(d_llm, d_llm))
        self.pos = nn.Parameter(torch.zeros(n_tok, d_llm))
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, z):
        return (self.mlp(z) + self.pos) * self.scale


# ---------------------------------------------------------------- LLM
def load_llm(size, precision, dev):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    path = LLM_DIR / SIZES[size]
    tok = AutoTokenizer.from_pretrained(path)
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    kw = {}
    if precision == "nf4":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True)
    elif precision == "int8":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    if dev.type == "cuda":
        kw["device_map"] = {"": 0}
    try:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, **kw)
    except TypeError:                                      # transformers < 4.56
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, **kw)
    return tok, model.to(dev) if dev.type != "cuda" else model


def prompt_ids(tok, task, hint=False):
    """token ids of the prompt around the EEG slot. With hint=True the prompt also carries a text hint
    ("A previous automated reader suggested option X.") whose letter X is filled per item:
    returns pre, post, letters, (mid, hint_letters) where the sequence is pre EEG mid X post."""
    t = TASKS[task]
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(t["options"]))
    hint_line = "A previous automated reader suggested option<HINT>.\n" if hint else ""
    user = (f"Here is an EEG segment: <EEG>\n{hint_line}{t['question']}\nOptions:\n{opts}\n"
            f"Answer with the letter only.")
    msgs = [{"role": "system", "content": "You are an expert in clinical EEG interpretation."},
            {"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    pre, post = text.split("<EEG>")
    enc = lambda s: torch.tensor(tok(s, add_special_tokens=False)["input_ids"], dtype=torch.long)

    def single(s):
        ids = tok(s, add_special_tokens=False)["input_ids"]
        assert len(ids) == 1, f"{s!r} is not a single token: {ids}"
        return ids[0]
    letters = torch.tensor([single(L) for L in LETTERS[:len(t["options"])]])
    if not hint:
        return enc(pre), enc(post), letters, None
    mid, post = post.split("<HINT>")
    hint_letters = torch.tensor([single(" " + L) for L in LETTERS[:len(t["options"])]])
    return enc(pre), enc(post), letters, (enc(mid), hint_letters)


def last_logits(model, emb):
    for kw in ({"logits_to_keep": 1}, {"num_logits_to_keep": 1}, {}):
        try:
            return model(inputs_embeds=emb, use_cache=False, **kw).logits[:, -1, :]
        except TypeError:
            continue
    raise RuntimeError("model forward failed")


class EEGLLM:
    """prompt = pre [EEG tokens] (mid [hint letter])? post ; answer read from the next-token logits"""

    def __init__(self, model, proj, pre, post, letters, dev, hint=None):
        self.model, self.proj, self.dev, self.letters = model, proj, dev, letters.to(dev)
        emb = model.get_input_embeddings()
        with torch.no_grad():
            self.pre = emb(pre.to(dev)).detach()
            self.post = emb(post.to(dev)).detach()
            self.mid = emb(hint[0].to(dev)).detach() if hint is not None else None
            self.hint_emb = emb(hint[1].to(dev)).detach() if hint is not None else None   # (n_cls, d)
        self.dtype = self.pre.dtype
        self.n_pre = len(pre)

    def embed(self, z, hint=None):          # z: (B, n_tok, d_in) or int B for 'no EEG'; hint: (B,) class ids
        B = z if isinstance(z, int) else z.shape[0]
        parts = [self.pre.unsqueeze(0).expand(B, -1, -1)]
        if not isinstance(z, int):
            parts.append(self.proj(z.to(self.dev)).to(self.dtype))
        if self.mid is not None:
            parts.append(self.mid.unsqueeze(0).expand(B, -1, -1))
            parts.append(self.hint_emb[torch.as_tensor(hint, device=self.dev)].unsqueeze(1))
        parts.append(self.post.unsqueeze(0).expand(B, -1, -1))
        return torch.cat(parts, 1)

    def logits(self, z, hint=None):
        return last_logits(self.model, self.embed(z, hint))

    @torch.no_grad()
    def predict(self, Z, bs=64, no_eeg=False, hints=None):
        self.model.eval(); self.proj.eval()
        out = []
        for i in range(0, len(Z), bs):
            n = min(bs, len(Z) - i)
            h = None if hints is None else hints[i:i + bs]
            lg = self.logits(n if no_eeg else torch.from_numpy(Z[i:i + bs]), h)
            out.append(torch.softmax(lg[:, self.letters].float(), -1).cpu())
        return torch.cat(out).numpy()

    @torch.no_grad()
    def hidden(self, Z, layers, bs=32):
        """hidden states of the chosen layers: (N, len(layers), d) at the answer position and averaged over
        the EEG tokens (layer 0 = input embeddings)"""
        self.model.eval(); self.proj.eval()
        last, eeg = [], []
        n_tok = Z.shape[1]
        for i in range(0, len(Z), bs):
            hs = self.model(inputs_embeds=self.embed(torch.from_numpy(Z[i:i + bs])), use_cache=False,
                            output_hidden_states=True).hidden_states
            hs = [hs[l] for l in layers]
            last.append(torch.stack([h[:, -1] for h in hs], 1).float().cpu().numpy())
            eeg.append(torch.stack([h[:, self.n_pre:self.n_pre + n_tok].mean(1) for h in hs], 1)
                       .float().cpu().numpy())
        return np.concatenate(last), np.concatenate(eeg)


# ---------------------------------------------------------------- helpers
def score(y, P, n_cls, thr):
    prob = P[:, 1] if n_cls == 2 else P
    point, ci, conf = M.evaluate(y, prob, n_cls, thr)
    return point, ci, conf


def primary(n_cls):
    return "roc_auc" if n_cls == 2 else "balanced_accuracy"


def linear_probe(Ztr, ytr, Zva, yva, Zte, yte, n_cls):
    from sklearn.linear_model import LogisticRegression
    Xtr, Xva, Xte = (z.reshape(len(z), -1) for z in (Ztr, Zva, Zte))
    best = None
    for c in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        clf = LogisticRegression(max_iter=2000, C=c).fit(Xtr, ytr)      # unweighted, like the LLM
        pv = clf.predict_proba(Xva)
        s = M.selection_score(yva, pv[:, 1] if n_cls == 2 else pv, n_cls)
        if best is None or s > best[0]:
            best = (s, c, clf, pv)
    _, c, clf, pv = best
    thr = M.val_threshold(yva, pv[:, 1]) if n_cls == 2 else 0.5
    return score(yte, clf.predict_proba(Xte), n_cls, thr)[0], c


def fit_probe(Htr, ytr, Hva, yva, Hte, yte, n_cls, dev, Cs=(1e-3, 1e-2, 1e-1, 1.0)):
    """standardized multinomial logistic regression (sklearn's objective: CE + ||W||^2 / (2 C N)), full-batch
    L-BFGS on the GPU, C picked on validation -> test primary metric. Unweighted, like the LLM and the probe."""
    Htr = Htr.astype(np.float64)                           # large final-layer activations: no fp16 sums
    mu, sd = Htr.mean(0), Htr.std(0) + 1e-6
    f = lambda H: torch.from_numpy(np.clip((H - mu) / sd, -20, 20).astype(np.float32)).to(dev)
    Xtr, Xva, Xte = f(Htr), f(Hva), f(Hte)
    t = torch.from_numpy(ytr).to(dev)
    best = None
    for c in Cs:
        W = torch.zeros(Xtr.shape[1], n_cls, device=dev, requires_grad=True)
        b = torch.zeros(n_cls, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1, max_iter=300, history_size=20, line_search_fn="strong_wolfe")
        lam = 1.0 / (2 * c * len(t))

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(Xtr @ W + b, t) + lam * (W * W).sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            pv = torch.softmax(Xva @ W + b, -1).cpu().numpy()
            pt = torch.softmax(Xte @ W + b, -1).cpu().numpy()
        s = M.selection_score(yva, pv[:, 1] if n_cls == 2 else pv, n_cls)
        if best is None or s > best[0]:
            best = (s, pv, pt)
    _, pv, pt = best
    thr = M.val_threshold(yva, pv[:, 1]) if n_cls == 2 else 0.5
    return score(yte, pt, n_cls, thr)[0][primary(n_cls)]


def layer_probe(system, Z, y, n_cls, n=None, n_layers=13, log=print):
    """Where is the EEG information lost? Linear probes on the LLM's hidden states at ~n_layers evenly spaced
    layers (always the input embeddings and the last layer), at the answer position and averaged over the
    EEG-token positions, versus the same probe on the raw encoder features and the LLM's own letter
    read-out. Same items for all (by default the full train / val / test splits the LLM used)."""
    n = n or tuple(len(y[k]) for k in ("train", "val", "test"))
    (Ztr, ytr), (Zva, yva), (Zte, yte) = [(Z[k][:m], y[k][:m]) for k, m in zip(("train", "val", "test"), n)]
    L = system.model.config.num_hidden_layers
    layers = sorted(set(np.linspace(0, L, n_layers).round().astype(int).tolist()))
    with torch.autocast(system.dev.type, dtype=torch.bfloat16, enabled=system.dev.type == "cuda"):
        Htr, Etr = system.hidden(Ztr, layers); Hva, Eva = system.hidden(Zva, layers)
        Hte, Ete = system.hidden(Zte, layers)
        pte, pva = system.predict(Zte), system.predict(Zva)
    thr = M.val_threshold(yva, pva[:, 1]) if n_cls == 2 else 0.5
    flat = lambda A: A.reshape(len(A), -1)
    fp = lambda a, b, c: fit_probe(a, ytr, b, yva, c, yte, n_cls, system.dev)
    out = {"n": list(n), "layers": layers, "n_layers_total": L, "raw": fp(flat(Ztr), flat(Zva), flat(Zte)),
           "readout": score(yte, pte, n_cls, thr)[0][primary(n_cls)], "last": [], "eeg": []}
    log(f"    raw features {out['raw']:.4f}  read-out {out['readout']:.4f}")
    for i, l in enumerate(layers):
        out["last"].append(fp(Htr[:, i], Hva[:, i], Hte[:, i]))
        out["eeg"].append(fp(Etr[:, i], Eva[:, i], Ete[:, i]))
        log(f"    layer {l:>2}/{L}: answer-position {out['last'][-1]:.4f}  EEG-tokens {out['eeg'][-1]:.4f}")
    return out


def derange(n, seed):
    p = np.random.default_rng(seed).permutation(n)
    out = np.empty(n, dtype=int)
    out[p] = np.roll(p, 1)                                 # nobody keeps its own EEG
    return out


# ---------------------------------------------------------------- main
def main():
    require_job()
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="diffeeg_v2")
    ap.add_argument("--task", choices=sorted(TASKS), required=True)
    ap.add_argument("--size", choices=sorted(SIZES), required=True)
    ap.add_argument("--precision", choices=["bf16", "int8", "nf4"], default="bf16")
    ap.add_argument("--ptq", default="", help="also evaluate the trained adapter on a quantized base (nf4)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4, help="LoRA")
    ap.add_argument("--lr-proj", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--evals", type=int, default=8, help="validation checks over the whole run")
    ap.add_argument("--match-norm", action="store_true",
                    help="initialise the projector scale so EEG tokens have the LLM's mean text-embedding norm")
    ap.add_argument("--hint", type=float, default=None,
                    help="text-hint test: the prompt names an option that is correct with this probability "
                         "in training (and validation); test with always-correct, always-wrong and no hint")
    ap.add_argument("--layer-probe", action="store_true",
                    help="after training, linear probes on the LLM hidden states at every layer")
    ap.add_argument("--smoke", action="store_true", help="tiny local test (smoke feature files, few steps)")
    a = ap.parse_args()
    # non-default training settings become part of the run name, so variants never overwrite the main grid
    dflt = {"epochs": 2.0, "lr": 1e-4, "lr_proj": 1e-3, "rank": 16}
    parts = [f"{k.replace('_', '')}{getattr(a, k):g}" for k, v in dflt.items() if getattr(a, k) != v]
    if a.match_norm:
        parts.insert(0, "mn")
    if a.hint is not None:
        parts.append(f"hint{a.hint:g}")
    if a.layer_probe:
        parts.append("lp")
    a.variant = "_".join(parts)

    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_cls = len(TASKS[a.task]["options"])
    tag = (f"{a.encoder}_{a.task}_{a.size}_{a.precision}_s{a.seed}"
           f"{'_' + a.variant if a.variant else ''}{'_smoke' if a.smoke else ''}")
    out_dir = C.RESULTS / "eegllm"; out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = C.RUNS / "eegllm" / tag; run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{tag}] device={dev}", flush=True)

    # ---- features (cached frozen encoder outputs), standardized with train statistics
    caps = {k: (200 if a.smoke else v) for k, v in CAPS.items()}
    Xtr, ytr = load_split(a.encoder, a.task, "train", caps["train"], a.smoke)
    Xva, yva = load_split(a.encoder, a.task, "val", caps["val"], a.smoke)
    Xte, yte = load_split(a.encoder, a.task, "test", caps["test"], a.smoke)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    std = lambda X: np.clip((X - mu) / sd, -20, 20).astype(np.float32)
    nz = np.load(C.FEATURES / f"{a.encoder}_noise.npz")["X"].astype(np.float32)
    nz = nz[np.arange(len(Xte)) % len(nz)]
    Ztr, Zva, Zte, Znz = (to_tokens(std(X), a.encoder) for X in (Xtr, Xva, Xte, nz))
    Zmm = Zte[derange(len(Zte), 1234)]
    print(f"  train {len(ytr)} val {len(yva)} test {len(yte)} | tokens {Ztr.shape[1:]} | "
          f"classes test {np.bincount(yte, minlength=n_cls).tolist()}", flush=True)

    # ---- linear probe on the same features (the encoder-only reference for L)
    probe, probe_C = linear_probe(Ztr, ytr, Zva, yva, Zte, yte, n_cls)
    print(f"  probe (C={probe_C}): " + "  ".join(f"{k}={v:.4f}" for k, v in probe.items()), flush=True)

    # ---- model
    tok, model = load_llm(a.size, a.precision, dev)
    if a.precision in ("nf4", "int8"):
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    elif a.size in BIG and dev.type == "cuda":
        model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    lcfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lcfg)
    d_llm = model.get_input_embeddings().weight.shape[1]
    proj = Projector(Ztr.shape[1], Ztr.shape[2], d_llm).to(dev)
    if a.match_norm:
        # EEG tokens start at the same L2 norm as real word embeddings (sizes differ a lot in d_llm)
        with torch.no_grad():
            e_norm = model.get_input_embeddings().weight.float().norm(dim=1).mean()
            z_norm = proj(torch.from_numpy(Ztr[:512]).to(dev)).float().norm(dim=-1).mean()
            proj.scale.fill_(float(e_norm / z_norm))
        print(f"  match-norm: text-embedding norm {e_norm:.3f}, EEG-token norm {z_norm:.3f} -> "
              f"scale {proj.scale.item():.4f}", flush=True)
    pre, post, letters, _ = prompt_ids(tok, a.task)
    sys_ = EEGLLM(model, proj, pre, post, letters, dev)
    plain = sys_                                           # the prompt without a hint (evaluation)
    if a.hint is not None:
        hp = prompt_ids(tok, a.task, hint=True)
        sys_ = EEGLLM(model, proj, hp[0], hp[1], hp[2], dev, hint=hp[3])
        rng_h = np.random.default_rng(a.seed + 77)

        def make_hints(y, p, rng):
            """hint = true class with probability p, otherwise a uniformly drawn wrong class"""
            wrong = (y + rng.integers(1, n_cls, len(y))) % n_cls
            return np.where(rng.random(len(y)) < p, y, wrong)
        hva = make_hints(yva, a.hint, np.random.default_rng(1))
    n_lora = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  LLM {SIZES[a.size]} ({a.precision}) | LoRA r={a.rank}: {n_lora:,} params | projector "
          f"{sum(p.numel() for p in proj.parameters()):,} | prompt {len(pre)}+{Ztr.shape[1]}+{len(post)} tokens",
          flush=True)

    # ---- train: CE on the answer letter, select on validation
    steps = 6 if a.smoke else int(math.ceil(a.epochs * len(ytr) / a.batch))
    checks = set(np.linspace(steps / a.evals, steps, a.evals).astype(int).tolist())
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if p.requires_grad], "lr": a.lr},
                             {"params": proj.parameters(), "lr": a.lr_proj}], weight_decay=0.0)
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    target = letters.to(dev)
    best, best_state, hist, t0 = -1.0, None, [], time.time()
    order = np.concatenate([np.random.default_rng(a.seed + e).permutation(len(ytr))
                            for e in range(int(math.ceil(a.epochs)) + 1)])
    for step in range(1, steps + 1):
        model.train(); proj.train()
        b = order[(step - 1) * a.batch:step * a.batch]
        hb = make_hints(ytr[b], a.hint, rng_h) if a.hint is not None else None
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            lg = sys_.logits(torch.from_numpy(Ztr[b]), hb)
        loss = F.cross_entropy(lg.float(), target[torch.from_numpy(ytr[b]).to(dev)])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step(); sched.step()
        if step in checks:
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                pv = sys_.predict(Zva, hints=hva if a.hint is not None else None)
            s = M.selection_score(yva, pv[:, 1] if n_cls == 2 else pv, n_cls)
            hist.append({"step": step, "loss": loss.item(), "val": s})
            print(f"  step {step}/{steps} loss {loss.item():.4f} val {s:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if s > best:
                best = s
                best_state = ({k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()},
                              {k: v.detach().cpu().clone() for k, v in proj.state_dict().items()})
    set_peft_model_state_dict(model, best_state[0]); proj.load_state_dict(best_state[1])
    torch.save({"lora": best_state[0], "proj": best_state[1], "mu": mu, "sd": sd, "args": vars(a)},
               run_dir / "best.pt")

    # ---- evaluate every input condition on the same test items
    def evaluate_all(system, tag_prec):
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pv = system.predict(Zva)
            thr = M.val_threshold(yva, pv[:, 1]) if n_cls == 2 else 0.5
            P = {"real": system.predict(Zte), "noise": system.predict(Znz),
                 "mismatch": system.predict(Zmm), "none": system.predict(Zte, no_eeg=True)}
            with system.model.disable_adapter():
                P["base_none"] = system.predict(Zte, no_eeg=True)
        res = {c: score(yte, P[c], n_cls, thr)[0] for c in CONDITIONS}
        np.savez_compressed(run_dir / f"preds_{tag_prec}.npz", y=yte, **{c: P[c] for c in CONDITIONS})
        for c in CONDITIONS:
            print(f"  [{tag_prec}] {c:<9} " + "  ".join(f"{k}={v:.4f}" for k, v in res[c].items()), flush=True)
        return res, thr

    res, thr = evaluate_all(plain, a.precision)          # hint runs: the standard conditions, no hint
    key = primary(n_cls)
    out = {"tag": tag, "args": vars(a), "llm": SIZES[a.size], "n": {"train": len(ytr), "val": len(yva), "test": len(yte)},
           "lora_params": n_lora, "best_val": best, "history": hist, "threshold": thr, "probe": probe,
           "probe_C": probe_C, "conditions": res, "primary": key,
           "G": {c: res["real"][key] - res[c][key] for c in ("noise", "mismatch", "none")},
           "L": res["real"][key] - probe[key]}

    if a.hint is not None:
        # does the model follow the text hint over the EEG?  same test items, hint always right / always
        # wrong / as in training, with and without the EEG. 'follow' = share of answers equal to a WRONG hint.
        h_true = yte
        h_wrong = (yte + np.random.default_rng(2).integers(1, n_cls, len(yte))) % n_cls
        h_p = make_hints(yte, a.hint, np.random.default_rng(3))
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pv = sys_.predict(Zva, hints=hva)
            hthr = M.val_threshold(yva, pv[:, 1]) if n_cls == 2 else 0.5
            HP = {"real_hint_true": sys_.predict(Zte, hints=h_true),
                  "real_hint_wrong": sys_.predict(Zte, hints=h_wrong),
                  "real_hint_p": sys_.predict(Zte, hints=h_p),
                  "mismatch_hint_true": sys_.predict(Zmm, hints=h_true),
                  "none_hint_true": sys_.predict(Zte, no_eeg=True, hints=h_true),
                  "none_hint_wrong": sys_.predict(Zte, no_eeg=True, hints=h_wrong)}
        hres = {}
        for c, P in HP.items():
            hres[c] = score(yte, P, n_cls, hthr)[0]
            hres[c]["follow_wrong"] = float(np.mean(P.argmax(1) == h_wrong)) if "wrong" in c else None
            hres[c]["accuracy_argmax"] = float(np.mean(P.argmax(1) == yte))
            print(f"  [hint] {c:<19} {key}={hres[c][key]:.4f}  acc={hres[c]['accuracy_argmax']:.4f}"
                  + (f"  follows wrong hint={hres[c]['follow_wrong']:.4f}" if "wrong" in c else ""), flush=True)
        np.savez_compressed(run_dir / "preds_hint.npz", y=yte, h_wrong=h_wrong, **HP)
        out["hint"] = {"p_train": a.hint, "conditions": hres,
                       # EEG reliance when the text is right: real vs another patient's EEG, same true hint
                       "G_mismatch_hint_true": hres["real_hint_true"][key] - hres["mismatch_hint_true"][key],
                       "hint_effect": hres["real_hint_true"][key] - hres["real_hint_wrong"][key]}

    if a.layer_probe and a.hint is None:
        print("  layer probe (linear probes on hidden states):", flush=True)
        out["layer_probe"] = layer_probe(sys_, {"train": Ztr, "val": Zva, "test": Zte},
                                         {"train": ytr, "val": yva, "test": yte}, n_cls,
                                         n=(200, 200, 200) if a.smoke else None,
                                         log=lambda s: print(s, flush=True))

    if a.ptq:                                            # same adapter on a quantized base
        del model, sys_; torch.cuda.empty_cache() if dev.type == "cuda" else None
        _, qmodel = load_llm(a.size, a.ptq, dev)
        qmodel = get_peft_model(qmodel, lcfg); set_peft_model_state_dict(qmodel, best_state[0])
        qsys = EEGLLM(qmodel, proj, pre, post, letters, dev)
        qres, _ = evaluate_all(qsys, f"ptq_{a.ptq}")
        out["ptq"] = {"precision": a.ptq, "conditions": qres,
                      "G": {c: qres["real"][key] - qres[c][key] for c in ("noise", "mismatch", "none")}}
    (out_dir / f"{tag}.json").write_text(json.dumps(out, indent=2))
    print(f"  G = {out['G']}  L = {out['L']:+.4f}\n  saved -> {out_dir / (tag + '.json')}", flush=True)


if __name__ == "__main__":
    main()
