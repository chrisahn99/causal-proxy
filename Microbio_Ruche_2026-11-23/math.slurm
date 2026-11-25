#!/bin/bash
set -euo pipefail
entry=${1:?chemin absolu de propagation/run.py}
stage=${2:?pilot, sweep ou learned}
out=${3:?dossier de sortie}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
exec "${MICROBIO_PYTHON:-python}" "$entry" run --stage "$stage" --task "${SLURM_ARRAY_TASK_ID:-0}" --out "$out"
