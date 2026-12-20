#!/usr/bin/env bash
set -euo pipefail
V="$(cd "$(dirname "$0")" && pwd)"
export V
export PYTHONPATH="$V/../../../src:$V/../scripts${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export PY="${PY:-python}"
"$PY" "$V/../scripts/prepare_grid.py"
mode=${1:-pilot}
[[ "$mode" == pilot || "$mode" == full ]] || { echo "Usage: bash drive.sh [pilot|full]" >&2; exit 2; }
if [[ "$mode" == pilot ]]; then worlds=(0 10 1 11); models=3; concurrency=8
else worlds=(0 10 1 11 2 12 3 13 4 14 5 15 6 16 7 17 8 18 9 19); models=100; concurrency=8
fi
export mode models
exec 8>"$V/$mode.lock"
flock -n 8 || { printf 'Calcul %s déjà en cours\n' "$mode"; exit 0; }
mkdir -p "$V/logs/$mode"
for w in "${worlds[@]}"; do for v in random_u nonlinear_h; do
 key=$(printf 'world_%02d' "$w")
 [[ -f "$V/$mode/$v/$key/complete.json" ]] || printf '%s %s\n' "$v" "$w"
done; done | xargs -r -n 2 -P "$concurrency" bash -c '"$PY" "$V/run.py" "$1" "$2" "$V/$mode" --models "$models" >> "$V/logs/$mode/$1-$2.log" 2>&1 || { tail -n 20 "$V/logs/$mode/$1-$2.log"; exit 1; }' _
find "$V/$mode" -name complete.json | wc -l
