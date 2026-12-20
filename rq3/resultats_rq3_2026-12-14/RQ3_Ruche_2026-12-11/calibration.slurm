#!/bin/bash
set -euo pipefail
kit=${1:?Absolute kit directory}
out=${2:?Absolute run directory}
method=${3:?Method}
reps=${4:?Repetitions}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$out/calibration"
exec "${MICROBIO_PYTHON:?Set MICROBIO_PYTHON}" "$kit/calibration.py" \
    --method "$method" --reps "$reps" --out "$out/calibration/$method.csv"
