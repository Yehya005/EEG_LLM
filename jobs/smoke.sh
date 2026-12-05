#!/bin/bash
#SBATCH --job-name=fmb_smoke
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# End-to-end check on tiny subsets: every dataset loads, both backbones embed, the probe
# runs, and fine-tuning with SSL trains + evaluates. CPU only (no GPU queue); nothing here
# goes into the table. Its timing lines also tell us how fast CPU extraction is.
set -euo pipefail
source jobs/common.sh

for ds in tusz tuab5s siena bonn tuev; do
  echo "=== data check: $ds"; $PY data.py $ds
done
for m in diffeeg_v1 diffeeg_v2; do
  $PY extract.py --model $m --dataset tuev --limit 600
  $PY probe.py --dataset tuev --models $m --smoke
done
$PY finetune.py --model diffeeg_v2 --dataset siena --tune partial --ssl flip --limit 400 --epochs 1 --batch 32
$PY finetune.py --model diffeeg_v1 --dataset tuev  --tune head    --ssl none --limit 600 --epochs 2 --batch 32
echo "SMOKE OK"
