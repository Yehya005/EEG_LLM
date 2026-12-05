#!/bin/bash
#SBATCH --job-name=eegllm_ctrl
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# Same-budget no-LLM control: projector + linear head, trained like the EEG-LLM.
# usage: sbatch jobs/eegllm_ctrl.sh --task tuab5s --width 896 --epochs 4 --seed 0
set -euo pipefail
source jobs/common.sh
$PY -u eegllm/mlp_control.py "$@"
