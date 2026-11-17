#!/bin/bash
#SBATCH --job-name=P02-ivae-cpu
#SBATCH --partition=cpu_med
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=P02-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the pipeline root}"
# Inherit the existing microbio environment activated before sbatch.
command -v python
python -c 'import cei_ivae, torch, causallearn; print("Environment OK")'
/usr/bin/time -v python P02_ruche/run_cpu.py "$@"
python P02_ruche/evaluate.py
