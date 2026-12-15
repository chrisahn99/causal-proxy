#!/bin/bash
#SBATCH --job-name=rq1_nonlineaire
#SBATCH --partition=cpu_med
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=90G
#SBATCH --array=0-6
#SBATCH --output=logs/rq1_nonlineaire_%A_%a.out

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
module purge
module load anaconda3/2023.09-0/none-none
source activate /gpfs/workdir/francoisx/envs/ivae

cd "$SLURM_SUBMIT_DIR"
DEBUT=$((SLURM_ARRAY_TASK_ID * 36))
FIN=$((DEBUT + 35))
if [ "$FIN" -gt 239 ]; then FIN=239; fi
seq "$DEBUT" "$FIN" | while read t; do
    [ -f resultats_nonlineaire/tache_$(printf %04d $t).csv ] || echo $t
done | xargs -P 36 -I{} python -W ignore rq1_protocole.py --mode nonlineaire --tache {}
