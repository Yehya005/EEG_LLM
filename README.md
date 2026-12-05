# Do EEG-Language Models Read the Brain?

Code for the paper *"Do EEG-Language Models Read the Brain? Grounding, LLM Scale and 4-bit Quantization in
an Encoder-Projector-LLM Pipeline for Clinical EEG"*. A frozen Diff-EEG V2 encoder feeds a small projector and a LoRA-tuned LLM (Qwen2.5-Instruct
0.5B/1.5B/3B/7B, SmolLM2-1.7B), which answers multiple-choice clinical questions on TUAB (normal vs
abnormal) and TUEV (six event types). We test whether the answers depend on the EEG, what the LLM adds
over a projector-only control, where information is lost (per-layer probes), how 4-bit precision
changes decisions, and how models combine EEG with a text hint.

## Where the code is
| Path | Role |
|---|---|
| `eegllm/llm_experiment.py` | one EEG-LLM run: projector + LoRA training, input controls (noise / mismatched / no EEG / base model), linear probe, per-layer probes (`--layer-probe`), text hints (`--hint p`), 4-bit PTQ re-evaluation (`--ptq nf4`) |
| `eegllm/mlp_control.py` | projector-only control (same projector and budget, no LLM) |
| `eegllm/extract_noise.py` | encoder features of Gaussian-noise input, for the noise control |
| `eegllm/summarize.py` | builds every results table (`results/EEGLLM.md`, `results/EEGLLM_layers.json`) |
| `jobs/eegllm*.sh`, `submit.sh` | Slurm job scripts and the launcher |
| `eegllm/RUNS.md` | every batch that was submitted, with its exact flags |
| `results/eegllm/`, `results/eegllm_ctrl/` | one JSON per run (all metrics, per seed) |
| `results/EEGLLM.md` | the final tables as printed by `summarize.py` |
| `config.py`, `data.py`, `backbones.py`, `metrics.py` | shared: paths, TUH splits, Diff-EEG V2 encoder, metrics |

## Reproduce
**Setup (once, on a login node: downloads and installs only).**
```bash
cp site.env.example site.env && nano site.env     # your Slurm account and data folder
source site.env
bash bootstrap.sh                                  # clones Diff-EEG V2 at a fixed commit, gets its checkpoint
bash setup_env.sh && bash setup_llm.sh             # Python env (versions in requirements.txt) + LLM weights
bash submit.sh eegllm_noise                        # noise-input features
```
Data: TUAB and TUEV from the Temple University Hospital EEG corpus (free, but a signed data agreement is
required, so the data are not included here). Preprocessing follows the Diff-EEG V2 pipeline:
22 channels, 256 Hz, 5 s windows. Encoder checkpoint: `best_EEGDIFF_V2.pth` (epoch 26), from the
Diff-EEG V2 repository.

**Each table of the paper** (batch numbers refer to `eegllm/RUNS.md`; all tables are then printed by
`bash submit.sh eegllm_table`):

| Paper | Batches |
|---|---|
| Table 1 (grounding), Figure 2 (LLM size) | 4, 6 (seeds 3-4), 7 |
| Table 2 (LLM term vs projector term) | 4, 5A (control), 6 (20 epochs) |
| Figure 3 (per-layer probes) | 5B |
| Table 3 (4-bit precision) | 1 (QLoRA), PTQ runs automatically inside every bf16 job of 4 and 7 |
| Table 4 (text hints) | 5C, 6 (seeds 3-4) |
| Table 5 (sensitivity) | 1, 2, 3, 4 |
| Table 6 (cost) | computed from the model configurations, no runs |

Compute: 304 Slurm jobs (286 completed, 18 failed and resubmitted) on A100 GPUs (MIG 3g.20gb slices; full A100 for 7B in bf16), 161 GPU-hours in total. `results/eegllm/` holds 200 distinct runs: 37 completed runs repeated a configuration and overwrote its file (1 pilot run; 24 bf16 first-grid jobs submitted twice with unchanged settings, which reproduced every test score to four decimals; 12 TUEV layer-probe runs repeated after the probe was moved from 4,000-item subsets to the full splits). No rerun changed a training setting.

---

## The wider benchmark this builds on (fm_bench)
The same repository holds the benchmark the EEG-LLM project grew out of: Diff-EEG V1 and V2 across
datasets, adaptation methods and other EEG foundation models. `store/` (upstream repos, weights, cached
features, checkpoints) is not in git because it is too large.

### Questions
1. How do Diff-EEG V1 and V2 compare with EEGDM, BIOT, LaBraM, CBraMod and EEGMamba on the same
   splits? (frozen linear probe)
2. Which way of adapting Diff-EEG works best: head only, partial fine-tune, full fine-tune?
3. Does Stage-I domain SSL (left/right flip prediction) help on top of partial fine-tuning?
4. Is the pretraining used at all? (fine-tuning from random init as the control)

### Datasets
`tusz` (seizure, 6.7% prevalence) · `tuab5s` (abnormal) · `siena` (seizure, 0.7%) · `bonn`
(seizure, 1 live channel) · `tuev` (6 event classes, BIOT protocol, 113k windows).
The four binary splits are identical to the Diff-EEG V2 authors' `benchmarking2`, so their published
probe numbers for the other models can be compared directly. TUEV validation is held out by
**patient**, because one event annotated on several channels becomes several copies of the
same window.

### Run it (from this folder, on a login node; heavy work always goes through sbatch)
```bash
source site.env
bash bootstrap.sh                                   # once: repos, checkpoints, permissions
bash setup_env.sh                                   # once: shared Python env in store/envs/fmb
bash setup_reve.sh                                  # once: REVE weights (accept terms on Hugging Face first)
sbatch jobs/smoke.sh                                # ~15 min end-to-end check; read logs/
bash submit.sh probes                               # Q1: 10 GPU + 5 CPU jobs
bash submit.sh finetune diffeeg_v2 siena,bonn,tuev 0    # Q2-Q4, seed 0 on the small sets first
bash submit.sh baselines tuab5s,tuev 0,1,2          # Table IX: 6 comparison models x 3 seeds
bash submit.sh table                                # results/TABLE.md, TABLE_IX.md, table_ix.tex
```
Submit from this folder: job logs go to `logs/` relative to it.

### Files
| File | Role |
|---|---|
| `config.py` | every path; V1 and V2 each paired with their own model code |
| `data.py` | datasets, splits (benchmarking2-identical), normalization, input views |
| `backbones.py` | Diff-EEG encoder (clean input, 5 timesteps, pooled levels) + unfreezing |
| `extract.py` / `probe.py` | frozen embeddings -> linear probe with bootstrap CIs |
| `finetune.py` | head / partial / full fine-tune, optional SSL, seeds, random-init control |
| `metrics.py` | binary + multi-class metrics, bootstrap CIs, validation criterion |
| `baselines.py` | Table IX models. From scratch: EEGNet, EEGConformer, ST-Transformer, SPaRCNet, ContraWR, CNN-Transformer, FFCL. Fine-tuned from released weights with each author's recipe: BIOT, LaBraM, CBraMod, REVE-Base (two stages: linear probe, then full fine-tune) |
| `setup_env.sh` / `setup_reve.sh` | one-time: shared Python env; REVE's gated weights (needs your Hugging Face token) |
| `make_table.py` | merges everything into `results/TABLE.md`, `table.csv`, and Table IX (`TABLE_IX.md`, `table_ix.tex`) |

### Notes
- The embedding feeds the **clean** window with the timestep label only. The V2 paper says it
  is noised first; the code does not, and the benchmark showed clean is better (0.813 vs 0.748).
- V1 attention mixes feature channels, V2 attention mixes time. The checkpoints have identical
  shapes, so each must be loaded with its own code (handled in `config.py`).
- Table IX re-runs every comparison model on our splits instead of quoting self-reported numbers. TUAB uses
  5 s windows (the published protocol uses 10 s), so absolute TUAB numbers are lower than in those papers
  for every model alike; the comparison between rows is what is fair.
- Binary metrics use a decision threshold chosen on validation (`metrics.val_threshold`), for all models.
