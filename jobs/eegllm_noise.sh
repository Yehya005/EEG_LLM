#!/bin/bash
#SBATCH --job-name=eegllm_noise
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# Encoder features of Gaussian-noise inputs (pretrained and random-init DiffEEG V2).
set -euo pipefail
source jobs/common.sh
$PY -u eegllm/extract_noise.py --model diffeeg_v2 --n 10000
$PY -u eegllm/extract_noise.py --model diffeeg_v2 --n 10000 --random-init
