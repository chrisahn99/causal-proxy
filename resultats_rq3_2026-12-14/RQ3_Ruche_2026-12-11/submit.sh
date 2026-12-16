#!/bin/bash
set -euo pipefail
kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
stage=${1:?Usage: bash submit.sh STAGE PART OUTPUT [ARRAY_INDICES]}
part=${2:?Specify core or kci}
out=${3:?Specify an output directory}
export MICROBIO_PYTHON=${MICROBIO_PYTHON:-$(command -v python)}
count=$("$MICROBIO_PYTHON" "$kit/campaign.py" count --stage "$stage" --part "$part")
[[ "$count" -gt 0 ]]
mkdir -p -- "$out/logs"
out=$(cd -- "$out" && pwd)
if [[ "$part" == kci ]]; then
    "$MICROBIO_PYTHON" "$kit/campaign.py" status --stage "$stage" --part core --out "$out"
    limit=${RQ3_CONCURRENCY:-12}
    wall=${RQ3_WALLTIME:-02:00:00}
else
    limit=${RQ3_CONCURRENCY:-24}
    wall=${RQ3_WALLTIME:-01:00:00}
fi
array=${4:-0-$((count-1))}
args=(--partition="${RQ3_PARTITION:-cpu_med}" --cpus-per-task=1 --mem="${RQ3_MEM:-4G}"
      --time="$wall" --array="$array%$limit" --job-name="rq3-$stage-$part"
      --output="$out/logs/$stage-$part-%A_%a.out" --error="$out/logs/$stage-$part-%A_%a.err")
if [[ -n "${RQ3_ACCOUNT:-}" ]]; then
    args+=(--account="$RQ3_ACCOUNT")
fi
sbatch --parsable "${args[@]}" "$kit/run.slurm" "$kit" "$out" "$stage" "$part"
