#!/bin/bash
#SBATCH --job-name=fmb_base
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# Table IX comparison models (EEGNet, EEGConformer, ST-Transformer, BIOT, LaBraM, CBraMod).
# usage: sbatch jobs/baselines.sh --model cbramod --dataset tuev --seed 0
# Resumable: if it hits the time limit, submit the same command again and it continues.
set -euo pipefail
source jobs/common.sh
$PY -u baselines.py "$@"
