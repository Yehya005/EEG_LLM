#!/bin/bash
# submit.sh -- queue fm_bench work in stages. Run from the fm_bench folder on a login node.
#
#   bash submit.sh probes [models] [datasets]
#       embeddings then linear probe (starts when the extraction finishes), all on CPU
#       (FMB_GPU=1 bash submit.sh probes ... to extract on a full GPU instead)
#       default: diffeeg_v1,diffeeg_v2 on all 5 datasets = 10 extract + 5 probe jobs
#
#   bash submit.sh finetune <model> <datasets> <seeds> [arms]
#       e.g. bash submit.sh finetune diffeeg_v2 siena,bonn,tuev 0
#       arms (default all):  head  partial  partial_flip  full  full_rand
#         partial_flip = Stage-I SSL (flip) on top of partial fine-tuning
#         full_rand    = full fine-tune from RANDOM init (is the pretraining used?)
#         full_lr4 / full_rand_lr4 = same, backbone lr 1e-4 (pretrained / random init)
#
#   bash submit.sh ablation [datasets] [seeds]      (default tuab5s,tuev 0,1,2)
#       pretrained vs random-init encoder: random-init extract + frozen probe, and
#       full_rand, full_lr4, full_rand_lr4 fine-tunes -> results/ABLATION.md via 'table'
#
#   bash submit.sh eegllm_noise                         noise-input features (once, before eegllm)
#   bash submit.sh eegllm [tasks] [sizes] [precisions] [seeds] [encoder]
#       EEG-LLM grounding grid, default tuab5s,tuev x 0.5b,1.5b,3b,7b x bf16,nf4 x 0,1,2, diffeeg_v2
#   bash submit.sh eegllm_table                         -> results/EEGLLM.md
#
#   bash submit.sh screen <datasets>      e.g. bash submit.sh screen tuep,parkinson,mumtaz_matched
#       cheap check before a full benchmark: frozen DiffEEG V2 probe, pretrained vs random init
#
#   bash submit.sh techniques [datasets] [seeds]      (default tuab5s,tuev 0,1,2)
#       fine-tuning techniques with gentle backbone adaptation (lr 1e-5): partial (+flip/+band SSL),
#       full, full + layer-wise lr decay, LP-FT, full + flip, and a random-init control
#
#   bash submit.sh labeleff [datasets] [seeds] [fractions]   (default tuab5s,tuev 0,1,2 0.01,0.05,0.1)
#       label efficiency, pretrained vs random init: frozen probe + full fine-tune (backbone lr 1e-4)
#       on a class-stratified fraction of the training labels -> results/LABEL_EFFICIENCY.md
#       (needs the random-init features from 'ablation'; 100% rows come from the ablation runs)
#
#   bash submit.sh baselines <datasets> <seeds> [models]
#       Table IX comparison models, e.g. bash submit.sh baselines tuab5s,tuev 0,1,2
#       models (default all): eegnet conformer sttransformer sparcnet contrawr cnntransformer ffcl
#                             biot labram cbramod reve
#
#   bash submit.sh table        -> rebuild results/TABLE.md and results/TABLE_IX.md + table_ix.tex
set -euo pipefail
cd "$(dirname "$0")"
[ -f site.env ] && source site.env    # SBATCH_ACCOUNT, DATASET_BASE (see site.env.example)
[ -n "${SBATCH_ACCOUNT:-}" ] || echo "warning: SBATCH_ACCOUNT not set (copy site.env.example to site.env)" >&2
mkdir -p logs
ALL_DS=tusz,tuab5s,siena,bonn,tuev

case "${1:-}" in
  probes)
    MODELS=${2:-diffeeg_v1,diffeeg_v2}; DSS=${3:-$ALL_DS}
    EXT=jobs/extract_cpu.sh; [ "${FMB_GPU:-0}" = 1 ] && EXT=jobs/extract.sh
    for ds in ${DSS//,/ }; do
      deps=""
      for m in ${MODELS//,/ }; do
        id=$(sbatch --parsable --job-name="ext_${m}_${ds}" $EXT "$m" "$ds")
        deps="${deps:+$deps:}$id"; echo "  extract $m $ds -> $id"
      done
      id=$(sbatch --parsable --dependency=afterok:$deps --job-name="probe_${ds}" jobs/probe.sh "$ds" "$MODELS")
      echo "  probe   $ds ($MODELS) -> $id (after $deps)"
    done ;;
  finetune)
    M=${2:?model}; DSS=${3:?datasets}; SEEDS=${4:?seeds}; ARMS=${5:-head,partial,partial_flip,full,full_rand}
    for ds in ${DSS//,/ }; do for s in ${SEEDS//,/ }; do for arm in ${ARMS//,/ }; do
      case $arm in
        head)         a="--tune head" ;;
        partial)      a="--tune partial" ;;
        partial_flip) a="--tune partial --ssl flip" ;;
        full)         a="--tune full" ;;
        full_rand)    a="--tune full --random-init" ;;
        # gentle adaptation (backbone lr 1e-5): the backbone moves but stays near the pretraining
        part5)         a="--tune partial --lr-backbone 1e-5" ;;
        part5_flip)    a="--tune partial --lr-backbone 1e-5 --ssl flip" ;;
        part5_band)    a="--tune partial --lr-backbone 1e-5 --ssl band" ;;
        full5)         a="--tune full --lr-backbone 1e-5" ;;
        full5_llrd)    a="--tune full --lr-backbone 1e-5 --llrd 0.5" ;;
        full5_lpft)    a="--tune full --lr-backbone 1e-5 --lpft-epochs 3" ;;
        full5_flip)    a="--tune full --lr-backbone 1e-5 --ssl flip" ;;
        full5_rand)    a="--tune full --lr-backbone 1e-5 --random-init" ;;
        full_lr4)      a="--tune full --lr-backbone 1e-4" ;;
        full_rand_lr4) a="--tune full --random-init --lr-backbone 1e-4" ;;
        *) echo "unknown arm $arm"; exit 1 ;;
      esac
      id=$(sbatch --parsable --job-name="ft_${M}_${ds}_${arm}_s${s}" jobs/finetune.sh \
             --model "$M" --dataset "$ds" --seed "$s" $a)
      echo "  $M $ds $arm seed=$s -> $id"
    done; done; done ;;
  ablation)
    # pretrained vs random-init DiffEEG V2 encoder: frozen probe + full fine-tune at two backbone lrs
    DSS=${2:-tuab5s,tuev}; SEEDS=${3:-0,1,2}
    for ds in ${DSS//,/ }; do
      id=$(sbatch --parsable --job-name="ext_diffeeg_v2_rand_${ds}" jobs/extract.sh diffeeg_v2 "$ds" --random-init)
      echo "  extract diffeeg_v2 (random init) $ds -> $id"
      id2=$(sbatch --parsable --dependency=afterok:$id --job-name="probe_abl_${ds}" jobs/probe.sh "$ds" diffeeg_v2,diffeeg_v2_rand)
      echo "  probe   $ds (pretrained + random) -> $id2 (after $id)"
    done
    bash "$0" finetune diffeeg_v2 "$DSS" "$SEEDS" full_rand,full_lr4,full_rand_lr4 ;;
  eegllm_noise)
    id=$(sbatch --parsable jobs/eegllm_noise.sh); echo "  noise features -> $id" ;;
  eegllm)
    # EEG-LLM grounding grid. bf16 runs also evaluate the same adapter on a 4-bit base (--ptq nf4).
    # extra training flags: EEGLLM_ARGS="--match-norm --epochs 4" bash submit.sh eegllm ...
    TASKS=${2:-tuab5s,tuev}; SZ=${3:-0.5b,1.5b,3b,7b}; PRECS=${4:-bf16,nf4}; SEEDS=${5:-0,1,2}; ENC=${6:-diffeeg_v2}
    XA=${EEGLLM_ARGS:-}; XN=$(echo "$XA" | tr -d ' -')
    for t in ${TASKS//,/ }; do for s in ${SZ//,/ }; do for p in ${PRECS//,/ }; do for seed in ${SEEDS//,/ }; do
      extra=""; [ "$p" = bf16 ] && extra="--ptq nf4"
      case "$XA" in *--hint*|*--layer-probe*) extra="" ;; esac     # analysis runs: no PTQ re-evaluation
      res=""; [ "$s" = 7b ] && [ "$p" = bf16 ] && res="--gres=gpu:a100:1 --mem=64G"
      res="$res --time=06:00:00"
      id=$(sbatch --parsable $res --job-name="llm_${ENC}_${t}_${s}_${p}_s${seed}${XN:+_$XN}" jobs/eegllm.sh \
             --encoder "$ENC" --task "$t" --size "$s" --precision "$p" --seed "$seed" $extra $XA)
      echo "  $ENC $t $s $p seed=$seed $XA -> $id"
    done; done; done; done ;;
  eegllm_ctrl)
    # same-budget control without the LLM (projector + linear head), widths of Qwen 0.5B/1.5B/3B/7B
    TASKS=${2:-tuab5s,tuev}; WS=${3:-896,1536,2048,3584}; SEEDS=${4:-0,1,2}; EPS=${5:-4}
    for t in ${TASKS//,/ }; do for w in ${WS//,/ }; do for e in ${EPS//,/ }; do for seed in ${SEEDS//,/ }; do
      id=$(sbatch --parsable --time=01:00:00 --mem=24G --job-name="ctrl_${t}_w${w}_e${e}_s${seed}" jobs/eegllm_ctrl.sh \
             --task "$t" --width "$w" --epochs "$e" --seed "$seed")
      echo "  control $t width=$w epochs=$e seed=$seed -> $id"
    done; done; done; done ;;
  eegllm_table)
    source jobs/common.sh >/dev/null; $PY eegllm/summarize.py ;;
  screen)
    # cheap screening of a new dataset: frozen DiffEEG V2 probe, pretrained vs random init
    for ds in ${2//,/ }; do
      a=$(sbatch --parsable --time=02:00:00 --job-name="ext_diffeeg_v2_${ds}" jobs/extract.sh diffeeg_v2 "$ds")
      b=$(sbatch --parsable --time=02:00:00 --job-name="ext_diffeeg_v2_rand_${ds}" jobs/extract.sh diffeeg_v2 "$ds" --random-init)
      c=$(sbatch --parsable --time=01:00:00 --dependency=afterok:$a:$b --job-name="probe_screen_${ds}" \
             jobs/probe.sh "$ds" diffeeg_v2,diffeeg_v2_rand)
      echo "  $ds: extract $a (pretrained), $b (random) -> probe $c"
    done ;;
  techniques)
    # fine-tuning techniques with gentle backbone adaptation -> results/FINETUNE_TECHNIQUES.md
    bash "$0" finetune diffeeg_v2 "${2:-tuab5s,tuev}" "${3:-0,1,2}" \
         part5,part5_flip,part5_band,full5,full5_llrd,full5_lpft,full5_flip,full5_rand ;;
  labeleff)
    # pretrained vs random-init DiffEEG V2 with a fraction of the training labels
    DSS=${2:-tuab5s,tuev}; SEEDS=${3:-0,1,2}; FRACS=${4:-0.01,0.05,0.1}
    for ds in ${DSS//,/ }; do
      id=$(sbatch --parsable --job-name="probe_eff_${ds}" jobs/probe.sh "$ds" diffeeg_v2,diffeeg_v2_rand \
             --train-fracs "$FRACS" --seeds "$SEEDS")
      echo "  probe $ds fractions $FRACS seeds $SEEDS -> $id"
      for f in ${FRACS//,/ }; do for s in ${SEEDS//,/ }; do for init in pre rand; do
        extra=""; [ $init = rand ] && extra="--random-init"
        id=$(sbatch --parsable --job-name="eff_${ds}_${init}_f${f}_s${s}" jobs/finetune.sh \
               --model diffeeg_v2 --dataset "$ds" --seed "$s" --tune full --lr-backbone 1e-4 \
               --train-frac "$f" $extra)
        echo "  finetune $ds $init frac=$f seed=$s -> $id"
      done; done; done
    done ;;
  baselines)
    DSS=${2:?datasets}; SEEDS=${3:?seeds}; MODELS=${4:-eegnet,conformer,sttransformer,sparcnet,contrawr,cnntransformer,ffcl,biot,labram,cbramod,reve}
    for ds in ${DSS//,/ }; do for s in ${SEEDS//,/ }; do for m in ${MODELS//,/ }; do
      id=$(sbatch --parsable --job-name="base_${m}_${ds}_s${s}" jobs/baselines.sh              --model "$m" --dataset "$ds" --seed "$s")
      echo "  $m $ds seed=$s -> $id"
    done; done; done ;;
  table)
    source jobs/common.sh >/dev/null; $PY make_table.py ;;
  *) sed -n '2,20p' "$0"; exit 1 ;;
esac
