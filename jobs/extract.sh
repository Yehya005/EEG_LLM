#!/bin/bash
#SBATCH --job-name=fmb_extract
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.out
# usage: sbatch jobs/extract.sh <diffeeg_v1|diffeeg_v2> <dataset> [--random-init]
set -euo pipefail
source jobs/common.sh
$PY -u extract.py --model "$1" --dataset "$2" "${@:3}"
