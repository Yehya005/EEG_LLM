"""Datasets, splits and per-model input views.

The four binary corpora (tuab5s, tusz, bonn, siena) reproduce Abdulkader's
benchmarking2/code/data_adapter.py + extract_features.get_splits EXACTLY: same folders in
the same order, same seeds, same caps. So the splits are identical and his published
probe numbers for the other foundation models (benchmarking2/results/probe_*.json) sit in
the same table as ours without re-running them.

TUEV (6-class, BIOT/LaBraM event protocol, processed_TUEV_events) is new. Its annotation
rows are per (channel, second), so one event marked on several channels yields several
windows with the SAME signal. A random validation split would put copies of one window on
both sides, so TUEV validation is held out by PATIENT instead.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

import config as C

D = C.DATA
D_TUAB = D / "TUAB/processed_tuab"
D_TUSZ = D / "THUSZ/edf/segment_5_eeg_all/BinaryClassification_Data"
D_EXT = D / "external_processed"
D_TUEV = D_EXT / "processed_TUEV_events"
NORM_EXT = C.V2_REPO / "benchmarking2/results/norm"      # bonn/siena stats, from the repo

TUEV_CLASSES = ["spsw", "gped", "pled", "eyem", "artf", "bckg"]   # BIOT label order (codes 1..6)

DATASETS = {
    "tuab5s": {
        "to_uv": 1.0, "norm": D_TUAB / "normalization",
        "classes": ["normal", "abnormal"],
        "splits": {
            "train": [(D_TUAB / "train-normal", 0), (D_TUAB / "train-seizure", 1)],
            "test":  [(D_TUAB / "test-normal", 0),  (D_TUAB / "test-seizure", 1)],
        },
    },
    "bonn": {
        # single-channel data zero-padded into 22 channels: only FP1 is live
        "to_uv": 1.0, "norm": NORM_EXT / "bonn",
        "classes": ["normal", "seizure"],
        "splits": {
            "train": [(D_EXT / "bonn/train-normal", 0), (D_EXT / "bonn/train-seizure", 1)],
            "test":  [(D_EXT / "bonn/test-normal", 0),  (D_EXT / "bonn/test-seizure", 1)],
        },
    },
    "siena": {
        "to_uv": 1e6, "norm": NORM_EXT / "siena",          # stored in VOLTS
        "classes": ["non-seizure", "seizure"],
        "splits": {
            "train": [(D_EXT / "siena/train-normal", 0), (D_EXT / "siena/train-seizure", 1)],
            "test":  [(D_EXT / "siena/test-normal", 0),  (D_EXT / "siena/test-seizure", 1)],
        },
    },
    "tusz": {
        "to_uv": 1.0, "norm": D / "THUSZ/edf/segment_5_eeg_all/normalization",
        "classes": ["non-seizure", "seizure"],
        "splits": {
            "train": [(D_TUSZ / "train-NS_converted", 0), (D_TUSZ / "train-seizure_converted", 1),
                      (D_TUSZ / "dev-non-seizure_converted", 0), (D_TUSZ / "dev-seizure_converted", 1)],
            "test":  [(D_TUSZ / "eval-non-seizure_converted", 0),
                      (D_TUSZ / "eval-seizure_converted", 1)],
        },
    },
    "tuev": {
        "to_uv": 1e6, "norm": C.NORM / "tuev",             # stored in VOLTS; stats computed by us
        "classes": TUEV_CLASSES,
        "group_val": True,                                  # hold out validation by patient
        # plain cross-entropy, the published TUEV protocol (BIOT, LaBraM, CBraMod, REVE):
        # class weights (~94x rarest vs background) made CBraMod never predict background
        "class_weights": False,
        "splits": {
            "train": [(D_TUEV / f"train-{c}", i) for i, c in enumerate(TUEV_CLASSES)],
            "test":  [(D_TUEV / f"test-{c}", i) for i, c in enumerate(TUEV_CLASSES)],
        },
    },
    # ---- external datasets processed by Abdulkader's dataset_tools/prepare_external_eeg.py into
    # the 22-channel / 256 Hz / 5 s frame (missing electrodes zero-filled). MNE reads EDF in
    # VOLTS -> to_uv 1e6 (checked by diag_scale.py). Normalization stats computed by us from
    # each dataset's own training windows. Validation: random 10 % of training windows per class
    # (no subject ids in these folders), test = the dataset's own held-out test folders.
    "mumtaz": {      # MDD vs healthy controls, 19 electrodes
        "to_uv": 1e6, "norm": C.NORM / "mumtaz",
        "classes": ["healthy", "mdd"],
        "splits": {
            "train": [(D_EXT / "mumtaz2016/train-healthy", 0), (D_EXT / "mumtaz2016/train-mdd", 1)],
            "test":  [(D_EXT / "mumtaz2016/test-healthy", 0),  (D_EXT / "mumtaz2016/test-mdd", 1)],
        },
    },
    "mumtaz_matched": {   # the CBraMod/REVE-matched Mumtaz preprocessing the paper reports
        "to_uv": 1e6, "norm": C.NORM / "mumtaz_matched",
        "classes": ["healthy", "mdd"],
        "splits": {
            "train": [(D_EXT / "mumtaz2016_matched/train-healthy", 0), (D_EXT / "mumtaz2016_matched/train-mdd", 1)],
            "test":  [(D_EXT / "mumtaz2016_matched/test-healthy", 0),  (D_EXT / "mumtaz2016_matched/test-mdd", 1)],
        },
    },
    # ---- 'arrays' format ({train,val,test}_X/_y/_subjects.npy + meta.json; 200 Hz, own channel
    # list): splits are SUBJECT-disjoint as provided, incl. validation. load_raw maps channels by
    # name into the 22 slots and resamples to 256 Hz, so every model and view works unchanged.
    "tuep": {        # TUH Epilepsy Corpus: epilepsy vs no-epilepsy patients, 19 channels, microvolts
        "format": "arrays", "root": D_EXT / "tuep", "to_uv": 1.0, "norm": C.NORM / "tuep",
        "classes": ["no_epilepsy", "epilepsy"],
    },
    "parkinson": {   # Parkinson's disease vs control, 60-channel 10-10 cap, microvolts
        "format": "arrays", "root": D_EXT / "parkinson", "to_uv": 1.0, "norm": C.NORM / "parkinson",
        "classes": ["control", "pd"],
    },
    "eegmmidb": {    # left vs right fist, executed movement (as in the paper's eval_eegmmidb_v2.sh)
        "to_uv": 1e6, "norm": C.NORM / "eegmmidb",
        "classes": ["left_fist", "right_fist"],
        "splits": {
            "train": [(D_EXT / "eegmmidb/train-left_fist", 0), (D_EXT / "eegmmidb/train-right_fist", 1)],
            "test":  [(D_EXT / "eegmmidb/test-left_fist", 0),  (D_EXT / "eegmmidb/test-right_fist", 1)],
        },
    },
}

TRAIN_CAP, VAL_CAP, TEST_CAP = 100_000, 20_000, 50_000
SPLIT_POLICY = {   # (cap, class_balanced); None = keep everything
    "tuab5s": dict(train=(TRAIN_CAP, True), val=(VAL_CAP, True), test=(TEST_CAP, False)),
    "tusz":   dict(train=(TRAIN_CAP, True), val=(VAL_CAP, True), test=(TEST_CAP, False)),
    "bonn":   dict(train=(None, False),     val=(None, False),   test=(None, False)),
    "siena":  dict(train=(None, False),     val=(None, False),   test=(None, False)),
    "tuev":   dict(train=(None, False),     val=(None, False),   test=(None, False)),
    "mumtaz":   dict(train=(None, False),   val=(None, False),   test=(None, False)),
    "eegmmidb": dict(train=(None, False),   val=(None, False),   test=(None, False)),
    "mumtaz_matched": dict(train=(None, False), val=(None, False), test=(None, False)),
}
SEED = 0


def use_class_weights(ds):
    """Class-weighted cross-entropy unless the dataset's protocol says otherwise."""
    return DATASETS[ds].get("class_weights", True)


def n_classes(ds):
    return len(DATASETS[ds]["classes"])


def subsample(index, limit):
    """Evenly spaced rows (for smoke tests): indices are sorted by class folder, so taking
    the first `limit` would drop whole classes."""
    if not limit or limit >= len(index):
        return index
    return [index[i] for i in np.linspace(0, len(index) - 1, limit).astype(int)]


def label_fraction(labels, frac, seed):
    """Positions of a class-stratified `frac` of the training rows (label-efficiency runs).
    Every class keeps the same share and at least one row; the subset depends on `seed`, and
    finetune.py and probe.py call this with the same arguments, so both see the same windows."""
    labels = np.asarray(labels)
    if frac >= 1:
        return np.arange(len(labels))
    rng = np.random.default_rng(10_000 + seed)
    keep = [rng.choice(np.where(labels == c)[0], size=max(1, int(round(frac * (labels == c).sum()))),
                       replace=False) for c in np.unique(labels)]
    return np.sort(np.concatenate(keep))


def batch_files(d):
    return sorted(f for f in glob.glob(str(Path(d) / "*_batch_*.npy")) if "_labels" not in f)


def build_index(ds, split):
    """(file, row, label) triples -- memory-light; the corpora are large."""
    if DATASETS[ds].get("format") == "arrays":
        root = Path(DATASETS[ds]["root"])
        y = np.load(root / f"{split}_y.npy")
        return [(str(root / f"{split}_X.npy"), i, int(l)) for i, l in enumerate(y)]
    idx = []
    for d, lab in DATASETS[ds]["splits"][split]:
        for f in batch_files(d):
            n = np.load(f, mmap_mode="r").shape[0]
            idx.extend((f, i, lab) for i in range(n))
    return idx


def patient_of(index):
    """Patient id per row, from prepare_tuev_events.py's *_meta.npz sidecars.
    TUH session names are <patient>_<session...>, so the patient is the first token."""
    cache, out = {}, []
    for f, r, _ in index:
        if f not in cache:
            meta = Path(f[:-len(".npy")] + "_meta.npz")
            cache[f] = np.load(meta, allow_pickle=True)["session"]
        out.append(str(cache[f][r]).split("_")[0])
    return np.array(out)


def _choose(index, cap, balanced, n_class, seed):
    labs = np.array([l for _, _, l in index])
    rng = np.random.default_rng(seed)
    if cap >= len(index):
        return list(range(len(index)))
    if balanced:
        per = cap // n_class
        keep = np.concatenate([rng.choice(np.where(labs == c)[0],
                                          size=min(per, int((labs == c).sum())),
                                          replace=False) for c in range(n_class)])
    else:
        keep = rng.choice(len(index), size=cap, replace=False)
    return sorted(keep.tolist())


def get_splits(ds):
    """Identical to benchmarking2's get_splits for the binary corpora."""
    cfg, n_class = DATASETS[ds], n_classes(ds)
    if cfg.get("format") == "arrays":            # subject-disjoint splits shipped with the data
        return {k: build_index(ds, k) for k in ("train", "val", "test")}
    tr_idx, te_idx = build_index(ds, "train"), build_index(ds, "test")
    rng = np.random.default_rng(SEED)
    va_sel = np.zeros(len(tr_idx), dtype=bool)
    if cfg.get("group_val"):
        pats = patient_of(tr_idx)
        uniq = np.unique(pats)
        k = max(1, int(round(0.1 * len(uniq))))
        held = set(rng.choice(uniq, size=k, replace=False).tolist())
        va_sel = np.array([p in held for p in pats])
    else:
        labs = np.array([l for _, _, l in tr_idx])
        for c in range(n_class):
            ci = np.where(labs == c)[0]
            k = max(1, int(round(0.1 * len(ci))))
            va_sel[rng.choice(ci, size=min(k, len(ci)), replace=False)] = True
    va_pool = [tr_idx[i] for i in np.where(va_sel)[0]]
    tr_pool = [tr_idx[i] for i in np.where(~va_sel)[0]]

    pol = SPLIT_POLICY[ds]
    def take(pool, key, seed):
        cap, bal = pol[key]
        if cap is None:
            return list(pool)
        return [pool[i] for i in _choose(pool, cap, bal, n_class, seed)]
    return {"train": take(tr_pool, "train", SEED),
            "val":   take(va_pool, "val",   SEED + 1),
            "test":  take(te_idx,  "test",  SEED + 2)}


# ---------------------------------------------------------------- normalization
def norm_stats(ds):
    """(mean, std), each shaped (1, 22, 1). Stats kept under store/norm (TUEV and the external
    datasets) are computed once from the dataset's own train split."""
    d = Path(DATASETS[ds]["norm"])
    if not (d / "mean.npy").exists():
        if Path(C.NORM) not in d.parents:
            raise FileNotFoundError(f"missing normalization stats for {ds}: {d}")
        _compute_norm(ds, d)
    mean = np.load(d / "mean.npy").reshape(1, -1, 1).astype(np.float32)
    std = np.load(d / "std.npy").reshape(1, -1, 1).astype(np.float32)
    return mean, std


def _compute_norm(ds, out, n=20_000):
    idx = build_index(ds, "train")
    rng = np.random.default_rng(SEED)
    pick = [idx[i] for i in sorted(rng.choice(len(idx), size=min(n, len(idx)), replace=False))]
    X, _ = load_raw(pick)
    mean = X.mean(axis=(0, 2)).reshape(-1, 1)
    std = X.std(axis=(0, 2)).reshape(-1, 1)
    out.mkdir(parents=True, exist_ok=True)
    for name, arr in (("std", std), ("mean", mean)):      # atomic: parallel jobs may race here;
        tmp = out / f"{name}.{os.getpid()}.tmp.npy"       # mean.npy (checked by norm_stats) last
        np.save(tmp, arr.astype(np.float32))
        os.replace(tmp, out / f"{name}.npy")
    print(f"  computed {ds} normalization from {len(pick):,} train windows -> {out}", flush=True)


# ---------------------------------------------------------------- loading + views
# 10-10 names -> the 22-slot 10-20 names (as in Abdulkader's prepare_external_eeg.py ALIASES)
ALIASES = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6", "TP9": "A1", "TP10": "A2"}
_FRAME_CACHE = {}


def _to_frame(x, root):
    """(N, C_src, T_src) at the dataset's own rate -> (N, 22, 1280) at 256 Hz. Electrodes are
    placed by NAME into the fixed 22 slots; absent electrodes stay zero (golden rule 1)."""
    if root not in _FRAME_CACHE:
        import json
        from math import gcd
        meta = json.loads((root / "meta.json").read_text())
        names = [ALIASES.get(c.upper(), c.upper()) for c in meta["channels"]]
        pairs = [(TARGET_CHANNELS.index(n), i) for i, n in enumerate(names) if n in TARGET_CHANNELS]
        fs = int(meta["fs"]); g = gcd(256, fs)
        # stored robust-scaled ((x - median) / IQR, clipped); undo with the per-channel IQR in
        # microvolts from meta.json so the physical-unit views (LaBraM/CBraMod/REVE) get uV
        n_src = len(meta["channels"])
        scale = np.asarray(meta.get("iqr_uV", [1.0] * n_src), dtype=np.float32)
        offset = np.asarray(meta.get("median_uV", [0.0] * n_src), dtype=np.float32)
        _FRAME_CACHE[root] = (pairs, 256 // g, fs // g, scale, offset)
    pairs, up, down, scale, offset = _FRAME_CACHE[root]
    out = np.zeros((x.shape[0], 22, x.shape[-1]), dtype=np.float32)
    for dst, src in pairs:
        out[:, dst] = x[:, src] * scale[src] + offset[src]
    out = resample_poly(out, up=up, down=down, axis=-1).astype(np.float32)
    return out[..., :1280] if out.shape[-1] >= 1280 else np.pad(out, [(0, 0), (0, 0), (0, 1280 - out.shape[-1])])


def load_raw(index):
    """Load (file, row, label) triples into memory as (N, 22, 1280) float32."""
    by_file = {}
    for pos, (f, r, l) in enumerate(index):
        by_file.setdefault(f, []).append((pos, r, l))
    X = np.empty((len(index), 22, 1280), dtype=np.float32)
    y = np.empty(len(index), dtype=np.int64)
    for f, rows in by_file.items():
        arr = np.load(f, mmap_mode="r")
        if f.endswith("_X.npy"):                  # 'arrays' format: map channels + resample
            order = sorted(rows, key=lambda t: t[1])
            X[[p for p, _, _ in order]] = _to_frame(np.asarray(arr[[r for _, r, _ in order]],
                                                               dtype=np.float32), Path(f).parent)
            y[[p for p, _, _ in order]] = [l for _, _, l in order]
            continue
        for pos, r, l in rows:
            s = np.asarray(arr[r], dtype=np.float32)
            if s.ndim == 2 and s.shape[0] != 22 and s.shape[1] == 22:
                s = s.T
            X[pos], y[pos] = s, l
    return X, y


TARGET_CHANNELS = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7",
                   "F8", "T3", "T4", "T5", "T6", "A1", "A2", "FZ", "CZ", "PZ", "ROC"]
CH_IDX = {c: i for i, c in enumerate(TARGET_CHANNELS)}
TCP_PAIRS = [("FP1", "F7"), ("F7", "T3"), ("T3", "T5"), ("T5", "O1"),
             ("FP2", "F8"), ("F8", "T4"), ("T4", "T6"), ("T6", "O2"),
             ("A1", "T3"), ("T3", "C3"), ("C3", "CZ"), ("C4", "CZ"),
             ("T4", "C4"), ("A2", "T4"),
             ("FP1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1"),
             ("FP2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2")]
BIOT16_IDX = [0, 1, 2, 3, 4, 5, 6, 7, 14, 15, 16, 17, 18, 19, 20, 21]
LABRAM_N_CH = 21


def to_bipolar(x):
    out = np.empty(x.shape[:-2] + (len(TCP_PAIRS), x.shape[-1]), dtype=np.float32)
    for i, (a, b) in enumerate(TCP_PAIRS):
        out[..., i, :] = x[..., CH_IDX[a], :] - x[..., CH_IDX[b], :]
    return out


def to_200hz(x, n=1000):
    y = resample_poly(x, up=200, down=256, axis=-1).astype(np.float32)
    return y[..., :n] if y.shape[-1] >= n else np.pad(y, [(0, 0)] * (y.ndim - 1) + [(0, n - y.shape[-1])])


def materialise(index, ds, view="diffeeg"):
    """Load + transform into the input view a given model was pre-trained on."""
    X, y = load_raw(index)
    to_uv = DATASETS[ds]["to_uv"]
    if view == "eegdm":
        X = to_200hz(to_bipolar(X)) * (to_uv * 1e-2)
    elif view == "labram":
        X = to_200hz(X[:, :LABRAM_N_CH, :]) * (to_uv / 100.0)
    elif view == "cbramod":
        X = to_200hz(to_bipolar(X))[:, BIOT16_IDX, :] * (to_uv / 100.0)
    elif view == "biot":
        X = to_200hz(to_bipolar(X))[:, BIOT16_IDX, :]
        X = X / (np.quantile(np.abs(X), 0.95, axis=-1, keepdims=True) + 1e-8)
    elif view == "reve":
        # REVE (El Ouahidi et al. 2025): 200 Hz, z-score with statistics across recordings,
        # clip at 15 s.d. 21 channels: its electrode-position bank has no ROC.
        mean, std = norm_stats(ds)
        X = to_200hz((X - mean) / (std + 1e-6))[:, :LABRAM_N_CH, :]
        X = np.clip(X, -15.0, 15.0)
    else:  # diffeeg: 22 monopolar @ 256 Hz, per-dataset channel-wise z-score
        mean, std = norm_stats(ds)
        X = (X - mean) / (std + 1e-6)
    return X.astype(np.float32), y


if __name__ == "__main__":
    import sys
    from guard import require_job
    require_job()                  # loads data: never on a login node
    for ds in (sys.argv[1:] or DATASETS):
        sp = get_splits(ds)
        print(f"=== {ds} ===")
        for k, v in sp.items():
            labs = np.bincount([l for _, _, l in v], minlength=n_classes(ds))
            print(f"  {k:<6} n={len(v):>8,}  " + "  ".join(
                f"{c}={n:,}" for c, n in zip(DATASETS[ds]["classes"], labs)))
        X, _ = materialise(sp["test"][:64], ds)
        print(f"  diffeeg view {X.shape}  p95|x|={np.percentile(np.abs(X), 95):.3f}")
