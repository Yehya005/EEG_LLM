#!/bin/bash
# One-time setup for the EEG-LLM grounding project. LOGIN NODE (downloads + pip only, no compute).
#   bash setup_llm.sh
# Installs transformers / peft / accelerate / bitsandbytes into the fm_bench env and downloads the
# Qwen2.5-Instruct family (0.5B, 1.5B, 3B, 7B; ~25 GB) into store/weights/llm. Compute nodes have no
# internet, so everything the jobs need must be fetched here.
set -eo pipefail
cd "$(dirname "$0")"
source jobs/common.sh
PIP="$PY -m pip"
for pkg in transformers peft accelerate bitsandbytes; do
  $PIP install --no-index "$pkg" 2>/dev/null && echo "  [ok] $pkg (Alliance wheel)" \
    || { $PIP install "$pkg" && echo "  [ok] $pkg (PyPI)"; }
done
$PY - <<'PYEOF'
import transformers, peft
print("transformers", transformers.__version__, "| peft", peft.__version__)
PYEOF
mkdir -p store/weights/llm
for m in Qwen2.5-0.5B-Instruct Qwen2.5-1.5B-Instruct Qwen2.5-3B-Instruct Qwen2.5-7B-Instruct; do
  if [ -f "store/weights/llm/$m/config.json" ] && ls store/weights/llm/$m/*.safetensors >/dev/null 2>&1; then
    echo "  [have] $m"; continue; fi
  $PY - "$m" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
m = sys.argv[1]
snapshot_download(f"Qwen/{m}", local_dir=f"store/weights/llm/{m}",
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "merges.txt"])
print("  [ok]", m)
PYEOF
done
# second LLM families. Llama 3.2 is gated: accept the licence on huggingface.co (meta-llama/Llama-3.2-1B-Instruct)
# with the account whose token is in ~/.cache/huggingface; if that fails, SmolLM2 (open) is the fallback.
for repo in meta-llama/Llama-3.2-1B-Instruct meta-llama/Llama-3.2-3B-Instruct HuggingFaceTB/SmolLM2-1.7B-Instruct; do
  m=${repo#*/}
  if [ -f "store/weights/llm/$m/config.json" ] && ls store/weights/llm/$m/*.safetensors >/dev/null 2>&1; then
    echo "  [have] $m"; continue; fi
  $PY - "$repo" <<'PYEOF' || echo "  [skip] $repo (gated or unavailable; accept its licence on the HF website)"
import sys
from huggingface_hub import snapshot_download
r = sys.argv[1]
snapshot_download(r, local_dir=f"store/weights/llm/{r.split('/')[1]}",
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "merges.txt"])
print("  [ok]", r)
PYEOF
done
du -sh store/weights/llm/* 2>/dev/null
echo "Done. Next: bash submit.sh eegllm_noise   (then)   bash submit.sh eegllm"
