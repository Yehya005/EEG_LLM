#!/bin/bash
# setup_env.sh -- build the shared Python environment for fm_bench (one time, LOGIN node).
#     bash setup_env.sh
#
# Installing packages is a light login-node task (and compute nodes have no internet).
# The environment lives in store/envs/fmb, inside the shared folder, so the whole team can
# use it; jobs/common.sh picks it up automatically once it exists.
# Alliance wheels first (--no-index: built for these clusters), PyPI only for the few
# packages the Alliance does not provide.
set -euo pipefail
FMB="$(cd "$(dirname "$0")" && pwd)"
ENV="$FMB/store/envs/fmb"
umask 002
set +u; module load python/3.11; set -u

if [ ! -x "$ENV/bin/python" ]; then
  virtualenv --no-download "$ENV"
fi
source "$ENV/bin/activate"
pip install --no-index --upgrade pip

# core (same stack diffeeg-env uses)
pip install --no-index torch numpy scipy scikit-learn matplotlib tqdm

# Table IX baselines: einops (CBraMod, LaBraM), timm (LaBraM), braindecode (EEGNet,
# EEGConformer, REVE), linear-attention-transformer (BIOT), huggingface_hub + safetensors
# (REVE weights)
for pkg in einops timm "braindecode>=1.3" linear-attention-transformer huggingface_hub safetensors; do   # REVE needs braindecode>=1.3
  pip install --no-index "$pkg" 2>/dev/null && echo "  [ok] $pkg (Alliance wheel)" \
    || { pip install "$pkg" && echo "  [ok] $pkg (PyPI)"; }
done

python - <<'EOF'
import torch, einops, timm, braindecode, linear_attention_transformer, sklearn, huggingface_hub, safetensors
from braindecode.models import REVE
print(f"  torch {torch.__version__} | timm {timm.__version__} | braindecode {braindecode.__version__}")
EOF
echo "Done: $ENV  (jobs use it automatically)"
