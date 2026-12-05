#!/bin/bash
#SBATCH --job-name=fmb_smoke_base
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:59:00
#SBATCH --output=logs/%x_%j.out
# CPU check that all eleven Table IX models load their weights, train one tiny epoch and
# evaluate, on a binary (TUAB) and the 6-class (TUEV) task. Nothing goes into the tables.
set -euo pipefail
source jobs/common.sh
MODELS="eegnet conformer sttransformer sparcnet contrawr cnntransformer ffcl biot labram cbramod"
if ls store/weights/reve-base/*.safetensors store/weights/reve-base/*.bin store/weights/reve-base/*.pth >/dev/null 2>&1; then
  MODELS="$MODELS reve"
else
  echo "(REVE skipped: weights not downloaded yet -- run setup_reve.sh, then rerun this test)"
fi
for m in $MODELS; do
  for ds in tuab5s tuev; do
    echo "=== $m $ds"
    $PY -u baselines.py --model $m --dataset $ds --limit 300 --epochs 1
  done
done
$PY -u finetune.py --model diffeeg_v2 --dataset tuev --tune partial --ssl flip --limit 300 --epochs 1 --batch 32
echo "SMOKE BASELINES OK"
