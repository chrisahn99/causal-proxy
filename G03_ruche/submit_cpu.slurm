#!/bin/bash
#SBATCH --job-name=G03-ivae-cpu
#SBATCH --partition=cpu_med
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=G03-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the pipeline root}"
# Activate the existing pipeline Python environment BEFORE sbatch.
# Add your usual Ruche partition/account options to sbatch if required.
command -v python
python -c 'import cei_ivae, torch, causallearn; print("Environment OK")'
/usr/bin/time -v python G03_ruche/run_cpu.py "$@"
python G03_ruche/evaluate.py
