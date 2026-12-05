"""Single source of truth for every path fm_bench uses.

Layout:
    fm_bench/          code, jobs, results (in git)
    fm_bench/store/    upstream repos, weights, features,
                                                              checkpoints (git-ignored: too big for
                                                              GitHub, and the repos have their own git)
The dataset root is $DATASET_BASE (set in site.env), so the same code runs on any cluster.
"""
import os
from pathlib import Path

CODE = Path(__file__).resolve().parent
RESULTS = CODE / "results"                       # small JSONs + tables (backed up to GitHub)

STORE = Path(os.environ.get("FMB_STORE", str(CODE / "store")))
SRC = STORE / "src"                              # upstream repos (cloned by bootstrap.sh)
WEIGHTS = STORE / "weights"
FEATURES = STORE / "features"                    # cached frozen embeddings (.npz)
RUNS = STORE / "runs"                            # fine-tune checkpoints
NORM = STORE / "norm"                            # normalization stats we compute ourselves

DATA = Path(os.environ.get("DATASET_BASE", str(CODE / "data")))   # set DATASET_BASE in site.env

V2_REPO = SRC / "Diff-EEG-V2"                    # Abdulkader's repo: V2 code, norm stats, published probes
V1_REPO = SRC / "diffeeg-ttt-research"           # Yehya's repo: V1 code

# V1 and V2 share class names but NOT behaviour: V1's attention mixes feature channels,
# V2's mixes time steps. Weight shapes are identical, so a V1 checkpoint loads silently
# into V2 code and computes the wrong function. Each checkpoint is paired with its own file.
BACKBONES = {
    "diffeeg_v1": dict(
        code=V1_REPO / "code" / "Diff_EEG_train.py",
        ckpt=WEIGHTS / "best_EEGDIFF2.pth",
        arch=dict(in_channels=22, model_channels=32, channel_multipliers=[1, 2, 4, 8],
                  num_res_blocks=2, time_emb_dim=512, dropout=0.1, attention_heads=8),
    ),
    "diffeeg_v2": dict(
        code=V2_REPO / "Diff_EEG_train_v2.py",
        ckpt=WEIGHTS / "best_EEGDIFF_V2.pth",
        arch=dict(in_channels=22, model_channels=64, channel_multipliers=[1, 2, 4, 8],
                  num_res_blocks=3, time_emb_dim=768, dropout=0.1, attention_heads=8),
    ),
}

PROBE_T = [50, 250, 500, 750, 950]

# Third-party models for the Table IX baselines, pinned to the commits benchmarking2 used
THIRD_PARTY = {
    "BIOT":    ("https://github.com/ycq091044/BIOT.git",      "d138e32634e52ae9fa6ec98ac9c4087b14ca869a"),
    "LaBraM":  ("https://github.com/935963004/LaBraM.git",    "c431221e6cfd23dbfa9950e0180682fb322b0548"),
    "CBraMod": ("https://github.com/wjq-learning/CBraMod.git", "b9e961003214326972c567eff390e75b0287e32a"),
}
BIOT_CKPT = SRC / "BIOT/pretrained-models/EEG-six-datasets-18-channels.ckpt"
LABRAM_CKPT = SRC / "LaBraM/checkpoints/labram-base.pth"
CBRAMOD_CKPT = WEIGHTS / "cbramod_pretrained_weights.pth"   # Hugging Face: weighting666/CBraMod
REVE_DIR = WEIGHTS / "reve-base"          # Hugging Face brain-bzh/reve-base (gated: accept terms first)
REVE_POS_DIR = WEIGHTS / "reve_positions"  # brain-bzh/reve-positions, prefetched (compute nodes are offline)
