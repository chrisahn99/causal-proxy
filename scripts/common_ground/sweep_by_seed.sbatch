#!/bin/bash
# One common-ground sweep, split by data seed: one array task per seed (docs/report/common_ground_guide.pdf).
#   sbatch --array=0-19 scripts/common_ground/sweep_by_seed.sbatch configs/common_ground/core.yaml results/common_ground/core
# Resumable: finished jobs and finished learner runs (checkpoints) are kept, so if the time limit is hit, submit the
# same command again. When every task is done, assemble runs.csv once:
#   python scripts/proxy_sweep.py --out results/common_ground/core --collect
#SBATCH --job-name=cg_sweep
#SBATCH --partition=cpu_med
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=90G
#SBATCH --output=logs/cg_%x_%A_%a.out
set -euo pipefail
CONFIG=${1:?config yaml}
OUT=${2:?output directory}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
module purge
module load anaconda3/2023.09-0/none-none
source activate "${CEI_ENV:?set CEI_ENV to your conda environment path}"
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$SLURM_SUBMIT_DIR/src:${PYTHONPATH:-}"
python scripts/proxy_sweep.py --config "$CONFIG" --out "$OUT" --workers $((SLURM_CPUS_PER_TASK - 2)) \
    --match "_s${SLURM_ARRAY_TASK_ID}_"
