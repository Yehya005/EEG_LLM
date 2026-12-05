#!/bin/bash
# setup_reve.sh -- download REVE-Base once (LOGIN node: a download, no computation).
#
# REVE's weights are gated. Before running this, once:
#   1. on huggingface.co (logged in): open https://huggingface.co/brain-bzh/reve-base,
#      accept the data-usage terms, and wait for access to be granted;
#   2. create a READ token at https://huggingface.co/settings/tokens;
#   3. on Narval:  source store/envs/fmb/bin/activate && hf auth login   (paste the token)
#      (older huggingface_hub: huggingface-cli login). The token stays in your home, private.
# Then:  bash setup_reve.sh
set -euo pipefail
FMB="$(cd "$(dirname "$0")" && pwd)"
W="$FMB/store/weights"
umask 002
set +u; module load python/3.11; source "$FMB/store/envs/fmb/bin/activate"; set -u

mkdir -p "$W/reve-base" "$W/reve_positions"
python - "$W" <<'EOF'
import sys
from huggingface_hub import snapshot_download, hf_hub_download
w = sys.argv[1]
p = snapshot_download("brain-bzh/reve-base", local_dir=f"{w}/reve-base")
print("  [ok] REVE-Base ->", p)
hf_hub_download("brain-bzh/reve-positions", "positions.json", local_dir=f"{w}/reve_positions")
print("  [ok] electrode position bank")
EOF
# braindecode looks for this exact file name in REVE_POSITIONS_PATH (compute nodes are offline)
cp "$W/reve_positions/positions.json" "$W/reve_positions/reve_positions.json"
ls -la "$W/reve-base"
echo "Done. Check with: sbatch jobs/smoke_baselines.sh   (REVE refuses to run if its weights do not match)"
