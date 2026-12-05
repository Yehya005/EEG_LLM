#!/bin/bash
#SBATCH --job-name=fmb_extract_cpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# CPU version of jobs/extract.sh: extraction is forward passes only, so it does not need to
# wait in the GPU queue. usage: sbatch jobs/extract_cpu.sh <diffeeg_v1|diffeeg_v2> <dataset>
set -euo pipefail
source jobs/common.sh
$PY -u extract.py --model "$1" --dataset "$2" "${@:3}"
