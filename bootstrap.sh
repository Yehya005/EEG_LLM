#!/bin/bash
# bootstrap.sh -- one-time setup of fm_bench inside the shared folder. Run on a LOGIN node: it only
# copies files, clones repos and downloads weights (light tasks; no computation)
# (compute nodes have no internet), from anywhere:
#     source site.env && bash bootstrap.sh
# Safe to re-run: every step skips what is already done.
set -euo pipefail
trap 'echo; echo "  [STOPPED] bootstrap failed at line $LINENO: $BASH_COMMAND"' ERR
FMB="$(cd "$(dirname "$0")" && pwd)"
STORE="${FMB_STORE:-$FMB/store}"
[ -f "$FMB/site.env" ] && source "$FMB/site.env"
GROUP=${FMB_GROUP:-}                 # optional: share the folder with a Unix group
V1_CKPT_SRC=${V1_CKPT_SRC:-}         # optional: existing V1 checkpoint (fm_bench V1 rows only)
# Pre-trained V2 backbone (epoch 26), OneDrive link from the Diff-EEG-V2 README
V2_URL='https://lauedu74602-my.sharepoint.com/:u:/g/personal/abedelkader_helwan_lau_edu_lb/IQAxsDKK45aFQKq4d7cWjAFGASe4yBa_WSTkasZ27cArqvE?e=nxesK2'

echo "== fm_bench: $FMB"
echo "== store   : $STORE"
umask 002
mkdir -p "$STORE"/{src,weights,features,runs,norm,envs} "$FMB"/{results,logs}

# Team access: group-owned, setgid so new files inherit the group, default ACL so they stay
# group-writable whatever the creator's umask.
if [ -n "$GROUP" ]; then
  chgrp -R "$GROUP" "$FMB" 2>/dev/null || true
  find "$FMB" -type d -exec chmod g+rwxs {} + 2>/dev/null || true
  setfacl -R -m g:"$GROUP":rwX "$FMB" 2>/dev/null || true
  setfacl -R -d -m g:"$GROUP":rwX "$FMB" 2>/dev/null || true
  echo "  [ok] group permissions set for $GROUP"
fi

echo "== source repositories"
clone() {
  if [ -d "$STORE/src/$1/.git" ]; then { git -C "$STORE/src/$1" pull --quiet --ff-only 2>/dev/null || true; echo "  [ok] $1 present"; }
  else git clone --quiet "$2" "$STORE/src/$1" && echo "  [ok] $1 cloned"; fi
}

# Table IX baselines: public repos, checked out at the exact commits benchmarking2 used
pinned() {
  local dir="$STORE/src/$1"
  [ -d "$dir/.git" ] || git clone --quiet "$2" "$dir"
  git -C "$dir" fetch --quiet origin "$3" 2>/dev/null || true
  git -C "$dir" checkout --quiet "$3" && echo "  [ok] $1 @ ${3:0:7}"
}
# Diff-EEG V2 (encoder) and V1 code, at the exact commits used for the paper
pinned Diff-EEG-V2          https://github.com/AbdulkaderHelwan/Diff-EEG-V2.git d112f1dd63f720890f0f0752c11e18c1bad09aa5
pinned diffeeg-ttt-research https://github.com/Yehya005/diffeeg-ttt-research.git 613dc30cbff8fb77fa22080cbef8d1c142666229
pinned BIOT    https://github.com/ycq091044/BIOT.git       d138e32634e52ae9fa6ec98ac9c4087b14ca869a
pinned LaBraM  https://github.com/935963004/LaBraM.git     c431221e6cfd23dbfa9950e0180682fb322b0548
pinned CBraMod https://github.com/wjq-learning/CBraMod.git b9e961003214326972c567eff390e75b0287e32a

echo "== checkpoints"
if [ -s "$STORE/weights/best_EEGDIFF2.pth" ]; then echo "  [ok] V1 present"
elif [ -n "$V1_CKPT_SRC" ]; then cp "$V1_CKPT_SRC" "$STORE/weights/" && echo "  [ok] V1 copied"
else echo "  [skip] V1 checkpoint (set V1_CKPT_SRC; not needed for the EEG-LLM experiments)"; fi

if [ ! -s "$STORE/weights/best_EEGDIFF_V2.pth" ]; then
  echo "  downloading V2 (466 MB) from OneDrive..."
  if wget -q --show-progress -O "$STORE/weights/best_EEGDIFF_V2.pth.part" "${V2_URL}&download=1" \
     && [ "$(stat -c %s "$STORE/weights/best_EEGDIFF_V2.pth.part")" -gt 100000000 ]; then
    mv "$STORE/weights/best_EEGDIFF_V2.pth.part" "$STORE/weights/best_EEGDIFF_V2.pth"
    echo "  [ok] V2 downloaded"
  else
    rm -f "$STORE/weights/best_EEGDIFF_V2.pth.part"
    echo "  [MANUAL] OneDrive refused a direct download. Download 'best_EEGDIFF_V2.pth' in your"
    echo "           browser from the link in the Diff-EEG-V2 README, then from your laptop:"
    echo "           scp best_EEGDIFF_V2.pth <user>@<cluster>:$STORE/weights/"
  fi
else echo "  [ok] V2 present"; fi

# CBraMod ships its weights on Hugging Face, not in the repo (BIOT and LaBraM ship theirs)
CB="$STORE/weights/cbramod_pretrained_weights.pth"
if [ ! -s "$CB" ]; then
  wget -q -O "$CB.part" https://huggingface.co/weighting666/CBraMod/resolve/main/pretrained_weights.pth \
    && [ "$(stat -c %s "$CB.part")" -gt 10000000 ] && mv "$CB.part" "$CB" && echo "  [ok] CBraMod weights downloaded" \
    || { rm -f "$CB.part"; echo "  [MANUAL] CBraMod weights failed to download (huggingface.co/weighting666/CBraMod)"; }
else echo "  [ok] CBraMod weights present"; fi
[ -s "$STORE/src/BIOT/pretrained-models/EEG-six-datasets-18-channels.ckpt" ] && echo "  [ok] BIOT weights present" || echo "  [MISSING] BIOT weights"
[ -s "$STORE/src/LaBraM/checkpoints/labram-base.pth" ] && echo "  [ok] LaBraM weights present" || echo "  [MISSING] LaBraM weights"

# No Python here: bootstrap runs on a LOGIN node, which is for light tasks only (file copies,
# git, downloads). Loading the models is checked on a compute node by jobs/smoke.sh.
echo; echo "Done. Next: sbatch jobs/smoke.sh   (from $FMB)"
