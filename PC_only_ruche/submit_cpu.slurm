#!/bin/bash
#SBATCH --job-name=PC-only
#SBATCH --partition=cpu_med
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=PC-only-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from pipeline root}"
command -v python
python -c 'import cei_ivae, causallearn; print("Environment OK")'
/usr/bin/time -v python PC_only_ruche/run_pc_only.py "$@"
