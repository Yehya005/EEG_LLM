#!/bin/bash
#SBATCH --job-name=fmb_ft
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# A 20 GB MIG slice of an A100 instead of a whole card: much shorter queue, and enough
# memory for these runs (use --batch 32 for --tune full on V2 if it runs out).
# usage: sbatch jobs/finetune.sh --model diffeeg_v2 --dataset siena --tune partial --ssl flip --seed 0
# Resumable: if it hits the time limit, submit the same command again and it continues.
set -euo pipefail
source jobs/common.sh
$PY -u finetune.py "$@"
