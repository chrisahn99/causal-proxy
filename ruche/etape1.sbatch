#!/bin/bash
# Etape 1 sur Ruche : un paquet de taches par element du job array.
# Lancer depuis la racine du depot :
#   python scripts/etape1.py --racine data/etape1 --taille-paquet 20 --lister
#   sbatch --array=0-<dernier indice>%200 ruche/etape1.sbatch
#SBATCH --job-name=etape1
#SBATCH --partition=cpu_short
#SBATCH --time=00:59:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=logs/etape1_%A_%a.out

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

module purge
module load anaconda3/2023.09-0/none-none
source activate ivae

cd "$SLURM_SUBMIT_DIR"
python scripts/etape1.py --racine data/etape1 --sortie results/etape1 --taille-paquet 20
