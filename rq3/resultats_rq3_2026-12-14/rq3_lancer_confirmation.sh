#!/bin/bash
set -euo pipefail

BASE="/gpfs/workdir/$USER/microbio"
KIT="$BASE/RQ3_Ruche_2026-12-11"
PY="$HOME/.conda/envs/microbio/bin/python"
SCRIPT="$HOME/rq3_confirmation_alignement.py"
MODE=${1:-lancer}

for file in "$SCRIPT" "$HOME/rq3_validation_alignement.py" "$HOME/rq3_pilote_alignement.py" "$KIT/design.py"; do
  if [[ ! -r "$file" ]]; then
    printf 'Fichier manquant : %s\n' "$file" >&2
    exit 1
  fi
done
if [[ ! -x "$PY" ]]; then
  printf 'Python microbio introuvable : %s\n' "$PY" >&2
  exit 1
fi

case "$MODE" in
  lancer)
    OUT="$BASE/rq3_alignement_confirmation_$(date +%Y%m%d_%H%M%S)"
    ARRAY='0-119'
    "$PY" "$SCRIPT" preflight --kit "$KIT"
    mkdir -- "$OUT"
    mkdir -- "$OUT/logs"
    ;;
  reprendre)
    OUT=${2:?Indiquer le dossier de résultats déjà créé}
    ARRAY=${3:?Indiquer les indices manquants séparés par des virgules}
    [[ -d "$OUT/logs" ]]
    ;;
  statut|synthese)
    OUT=${2:?Indiquer le dossier de résultats}
    CMD=status
    if [[ "$MODE" == synthese ]]; then CMD=summarize; fi
    exec "$PY" "$SCRIPT" "$CMD" --kit "$KIT" --out "$OUT"
    ;;
  *)
    printf 'Usage : bash %s {lancer|reprendre DOSSIER INDICES|statut DOSSIER|synthese DOSSIER}\n' "$0" >&2
    exit 2
    ;;
esac

printf -v WORKER 'export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; exec %q %q run --kit %q --out %q --task "$SLURM_ARRAY_TASK_ID"' \
  "$PY" "$SCRIPT" "$KIT" "$OUT"
printf -v SUMMARY 'exec %q %q summarize --kit %q --out %q' "$PY" "$SCRIPT" "$KIT" "$OUT"

JOB=$(sbatch --parsable --partition=cpu_med --cpus-per-task=1 --mem=4G --time=01:00:00 \
  --array="$ARRAY%16" --job-name=rq3-align-confirm \
  --output="$OUT/logs/monde-%A_%a.log" --wrap="$WORKER")
printf 'Tableau : %s\nDossier : %s\n' "$JOB" "$OUT"
AGG=$(sbatch --parsable --partition=cpu_med --cpus-per-task=1 --mem=4G --time=00:20:00 \
  --dependency="afterany:${JOB%%;*}" --job-name=rq3-confirm-summary \
  --output="$OUT/logs/synthese-%j.log" --wrap="$SUMMARY")
printf 'Synthèse : %s\n' "$AGG"
