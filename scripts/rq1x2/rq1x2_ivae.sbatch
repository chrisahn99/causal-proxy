#!/bin/bash
#SBATCH --job-name=rq1x2_ivae
#SBATCH --partition=cpu_med
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=90G
#SBATCH --output=logs/rq1x2_ivae_%j.out
# Balayage lineaire RQ1 x RQ2. Reprend automatiquement les jobs deja faits : relancer si la limite de 4 h est atteinte.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
module purge
module load anaconda3/2023.09-0/none-none
source activate /gpfs/workdir/francoisx/envs/ivae
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$SLURM_SUBMIT_DIR/src:$PYTHONPATH"
python scripts/proxy_sweep.py --config configs/proxy/rq1x2_ivaeeaire_complet.yaml \
    --out results/proxy/rq1x2_ivaeeaire --workers 38
