#!/bin/bash
#SBATCH --job-name=microbio-initial
#SBATCH --partition=cpu_med
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
set -euo pipefail
entry=${1:?Chemin absolu de run_initial.py}
paul=${2:?Checkout de Paul}
out=${3:?Dossier de sortie initial}
stage=${4:?Etape de calcul}
args=(--repo "$paul" --out "$out" "$stage")
if [[ "$stage" == b03-sweep ]]; then
    args+=(--block "${SLURM_ARRAY_TASK_ID:?Utiliser --array=0-26%4 pour b03-sweep}")
fi
cd "$paul"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
exec "${MICROBIO_PYTHON:-python}" "$entry" "${args[@]}"
