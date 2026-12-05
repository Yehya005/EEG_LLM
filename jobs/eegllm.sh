#!/bin/bash
#SBATCH --job-name=eegllm
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# EEG-LLM grounding run (one encoder x task x LLM size x precision x seed).
# usage: sbatch jobs/eegllm.sh --task tuab5s --size 1.5b --precision bf16 --seed 0 [--ptq nf4]
# submit.sh requests a full A100 for 7B in bf16.
set -euo pipefail
source jobs/common.sh
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
$PY -u eegllm/llm_experiment.py "$@"
