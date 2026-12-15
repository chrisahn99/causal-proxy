#!/bin/bash
# RQ1, iVAE neuronal : 180 taches, 5 jobs de 36 taches en parallele sur un noeud.
#SBATCH --job-name=rq1_neuronal
#SBATCH --partition=cpu_med
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=90G
#SBATCH --array=0-4
#SBATCH --output=logs/rq1_neuronal_%A_%a.out

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

module purge
module load anaconda3/2023.09-0/none-none
source activate /gpfs/workdir/francoisx/envs/ivae

cd "$SLURM_SUBMIT_DIR"
DEBUT=$((SLURM_ARRAY_TASK_ID * 36))
FIN=$((DEBUT + 35))
seq "$DEBUT" "$FIN" | xargs -P 36 -I{} \
    python rq1_correction_ivae_neuronal.py --tache {} --dossier resultats_neuronal
