#!/bin/bash
#SBATCH --job-name=fmb_diag_scale
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# CPU only, a few minutes: amplitude of every input view on TUAB vs TUEV.
set -euo pipefail
source jobs/common.sh
$PY -u diag_scale.py "$@"
