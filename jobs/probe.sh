#!/bin/bash
#SBATCH --job-name=fmb_probe
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# CPU only: logistic regression on cached features needs no GPU.
# usage: sbatch jobs/probe.sh <dataset> <model[,model...]> [probe.py options, e.g. --train-fracs 0.01,0.1 --seeds 0,1,2]
set -euo pipefail
source jobs/common.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
$PY -u probe.py --dataset "$1" --models "$2" "${@:3}"
