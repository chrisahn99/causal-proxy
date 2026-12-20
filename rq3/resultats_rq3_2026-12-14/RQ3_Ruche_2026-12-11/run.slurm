#!/bin/bash
set -euo pipefail
kit=${1:?Absolute kit directory}
out=${2:?Absolute run directory}
stage=${3:?Stage}
part=${4:?Part}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
exec "${MICROBIO_PYTHON:?Activate microbio and set MICROBIO_PYTHON}" "$kit/campaign.py" run \
    --stage "$stage" --part "$part" --out "$out" --task "${SLURM_ARRAY_TASK_ID:?Array index}"
