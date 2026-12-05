# EEG-LLM experiments: every batch that was submitted

This is the full list of Slurm batches behind the paper "Do EEG-Language Models Read the Brain?".
Each line runs from the repository folder on a cluster login node, after `source site.env`. `submit.sh` only calls `sbatch`; the
real work happens in the job scripts listed below, never on the login node.

| What runs | Job script | Python entry point |
|---|---|---|
| noise-input features (once) | `jobs/eegllm_noise.sh` | `eegllm/extract_noise.py` |
| one EEG-LLM run (task x LLM x precision x seed) | `jobs/eegllm.sh` | `eegllm/llm_experiment.py` |
| no-LLM projector-only control | `jobs/eegllm_ctrl.sh` | `eegllm/mlp_control.py` |
| results tables (CPU, seconds) | `submit.sh eegllm_table` | `eegllm/summarize.py` |

Extra training flags go through `EEGLLM_ARGS`; `submit.sh` adds them to every job of the batch
and to the run name (for example `_mn_epochs4`).

Arguments of `submit.sh eegllm`: `tasks sizes precisions seeds [encoder]`.
Sizes: `0.5b 1.5b 3b 7b` = Qwen2.5-Instruct, `smol1.7b` = SmolLM2-1.7B-Instruct.
Precisions: `bf16`, `nf4` (QLoRA). Encoder defaults to `diffeeg_v2`; `diffeeg_v2_rand` is
the same architecture with random weights.

## 0. Setup (once)
```bash
bash setup_llm.sh                 # downloads the LLM weights into store/weights/llm (login node, network only)
bash submit.sh eegllm_noise       # 1 job: encoder features of N(0,1) input, for the noise condition
```

## 1. First grid: 2 epochs (54 jobs)
```bash
bash submit.sh eegllm tuab5s,tuev 0.5b,1.5b,3b,7b bf16,nf4 0,1,2
bash submit.sh eegllm tuab5s,tuev 1.5b bf16 0,1,2 diffeeg_v2_rand
```

## 2. Projector norm matched to the LLM's word embeddings (24 jobs)
```bash
EEGLLM_ARGS="--match-norm" bash submit.sh eegllm tuab5s,tuev 0.5b,1.5b,3b,7b bf16 0,1,2
```

## 3. Training-length check on the large models (12 jobs)
```bash
EEGLLM_ARGS="--match-norm --epochs 4"           bash submit.sh eegllm tuab5s 3b,7b bf16 0,1,2
EEGLLM_ARGS="--match-norm --epochs 4 --lr 2e-4" bash submit.sh eegllm tuab5s 3b,7b bf16 0,1,2
```

## 4. Fair grid: every size at 4 epochs (24 + 6 jobs)
```bash
EEGLLM_ARGS="--match-norm --epochs 4"           bash submit.sh eegllm tuab5s 0.5b,1.5b bf16 0,1,2
EEGLLM_ARGS="--match-norm --epochs 4 --lr 2e-4" bash submit.sh eegllm tuab5s 0.5b,1.5b bf16 0,1,2
EEGLLM_ARGS="--match-norm --epochs 4"           bash submit.sh eegllm tuev 0.5b,1.5b,3b,7b bf16 0,1,2
# random encoder at the same setting
EEGLLM_ARGS="--match-norm --epochs 4 --lr 2e-4" bash submit.sh eegllm tuab5s 1.5b bf16 0,1,2 diffeeg_v2_rand
EEGLLM_ARGS="--match-norm --epochs 4"           bash submit.sh eegllm tuev 1.5b bf16 0,1,2 diffeeg_v2_rand
```

## 5. Paper round
```bash
# A: projector-only control, no LLM. 4 widths x 2 budgets (4 and 20 epochs) (48 jobs)
bash submit.sh eegllm_ctrl tuab5s,tuev 896,1536,2048,3584 0,1,2 4,20

# B: per-layer probes, each size at its best setting (24 jobs)
EEGLLM_ARGS="--match-norm --epochs 4 --layer-probe"           bash submit.sh eegllm tuab5s,tuev 0.5b,7b bf16 0,1,2
EEGLLM_ARGS="--match-norm --epochs 4 --lr 2e-4 --layer-probe" bash submit.sh eegllm tuab5s 1.5b,3b bf16 0,1,2
EEGLLM_ARGS="--match-norm --epochs 4 --layer-probe"           bash submit.sh eegllm tuev 1.5b,3b bf16 0,1,2

# C: text hints that are right 50% / 70% / 90% of the time (36 jobs)
for p in 0.5 0.7 0.9; do
  EEGLLM_ARGS="--match-norm --epochs 4 --hint $p" bash submit.sh eegllm tuab5s,tuev 0.5b,7b bf16 0,1,2
done
```

## 6. Final checks
```bash
# Does the LLM match the control at 20 epochs? (6 jobs)
EEGLLM_ARGS="--match-norm --epochs 20" bash submit.sh eegllm tuab5s,tuev 0.5b bf16 0,1,2

# Two more seeds for the 70% hint on TUAB, with matching no-hint runs (8 jobs)
EEGLLM_ARGS="--match-norm --epochs 4 --hint 0.7" bash submit.sh eegllm tuab5s 0.5b,7b bf16 3,4
EEGLLM_ARGS="--match-norm --epochs 4"            bash submit.sh eegllm tuab5s 0.5b,7b bf16 3,4
```

## 7. Second LLM family (6 jobs)
```bash
EEGLLM_ARGS="--match-norm --epochs 4" bash submit.sh eegllm tuab5s,tuev smol1.7b bf16 0,1,2
```

## 8. Tables
```bash
bash submit.sh eegllm_table       # writes results/EEGLLM.md and results/EEGLLM_layers.json
```

**Reruns.** Result files are named by configuration, so a rerun overwrites the earlier file. 37 completed runs did so:
- 1 pilot run (TUAB, 0.5B, seed 0) before batch 1;
- the 24 bf16 jobs of batch 1, submitted a second time on 16 November with unchanged settings. Every test score matched the first submission to four decimals, so training is deterministic for a fixed seed;
- the 12 TUEV layer-probe jobs of batch 5B, repeated after the first probe version (fitted on 4,000-item subsets, which gave invalid probes) was replaced by the full-split version.

No rerun changed a training setting. 18 further jobs failed and were resubmitted.

Per-run outputs land in `results/eegllm/<encoder>_<task>_<size>_<precision>_s<seed>[_flags].json`.
Cached features, LoRA adapters and per-item predictions stay in `store/` (not in git).
Data: TUH Abnormal (TUAB) and TUH Events (TUEV) require a signed TUH data agreement and are not
redistributed here.
