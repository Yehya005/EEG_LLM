"""Refuse to run heavy work on an Alliance LOGIN node.

Lab rule (Dr. Lina, Oct 2026): login nodes are for light tasks only; training, feature
extraction, preprocessing and any CPU/GPU/memory/I-O-heavy work must go through sbatch.
Every heavy entry point calls require_job() first. Inside a Slurm job SLURM_JOB_ID is set,
so it passes; on a login node (CC_CLUSTER set, no SLURM_JOB_ID) it stops with instructions.
Off the Alliance clusters (e.g. a laptop test) it does nothing.
"""
import os
import sys


def require_job():
    if os.environ.get("CC_CLUSTER") and not os.environ.get("SLURM_JOB_ID"):
        script = os.path.basename(sys.argv[0])
        sys.exit(f"\n[guard] {script} is heavy work and this is a LOGIN node "
                 f"({os.environ['CC_CLUSTER']}). Login nodes are for light tasks only.\n"
                 f"        Submit it instead, from the fm_bench folder, e.g.:\n"
                 f"            sbatch jobs/smoke.sh            (tests)\n"
                 f"            bash submit.sh ...              (real runs)\n"
                 f"        If unsure whether something may run here, ask Dr. Lina first.\n")
