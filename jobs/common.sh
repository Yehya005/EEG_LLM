# Sourced by every job: environment + paths. Keeps the job scripts one line long.
echo "[$(date)] host=$(hostname) cluster=${CC_CLUSTER:-?} job=${SLURM_JOB_ID:-none}"
trap 'echo "[job setup/run FAILED] line $LINENO: $BASH_COMMAND (exit $?)" >&2' ERR

# Environment setup runs with strict mode OFF: Lmod's `module` reads unset variables, and a
# helper that returns non-zero (e.g. a grep with no match) would otherwise end the job with
# no message at all. Strict mode comes back on for the real work.
set +euo pipefail
module load python/3.11
FMB=${FMB:-${SLURM_SUBMIT_DIR:-$(pwd)}}            # the fm_bench folder (submit from it)
[ -f "$FMB/site.env" ] && source "$FMB/site.env"
[ -n "${FMB_SITE_PATHS:-}" ] && [ -f "$FMB_SITE_PATHS" ] && source "$FMB_SITE_PATHS"
set -euo pipefail

umask 002
# CPU jobs: use exactly the cores Slurm gave us (PyTorch would otherwise see the whole node)
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
# shared env (setup_env.sh) if it exists, else the personal diffeeg-env
if [ -n "${FMB_PY:-}" ]; then PY=$FMB_PY
elif [ -x "$FMB/store/envs/fmb/bin/python" ]; then PY=$FMB/store/envs/fmb/bin/python
else PY=$HOME/diffeeg-env/bin/python; fi
cd "$FMB"
echo "python=$PY  DATASET_BASE=${DATASET_BASE:-<default>}"
[ -x "$PY" ] || { echo "python not found: $PY" >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
