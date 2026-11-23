#!/bin/bash
# Etape 1 sur Ruche, version "un noeud entier par job".
# La QOS limite le nombre de jobs simultanes par utilisateur : au lieu d'un job par
# paquet, chaque job prend 40 coeurs et execute 40 paquets en parallele.
# Element i du job array : paquets 40*i a 40*i + 39. Les paquets deja faits sont
# sautes, les paquets coupes reprennent la ou ils s'etaient arretes.
#
# Parametres (variables d'environnement, valeurs par defaut = etape 1) :
#   RACINE, SORTIE, TAILLE (taille des paquets), DERNIER (dernier indice de paquet),
#   OPTIONS (options supplementaires pour etape1.py)
# Exemples, depuis la racine du depot :
#   sbatch --array=0-12 ruche/etape1_noeud.sbatch
#   sbatch --array=0 --export=ALL,RACINE=data/etape1b,SORTIE=results/etape1b,TAILLE=22,DERNIER=39,OPTIONS="--u env random_group x_proxy --graines 0 1 2" ruche/etape1_noeud.sbatch
#SBATCH --job-name=etape1n
#SBATCH --partition=cpu_med
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=90G
#SBATCH --output=logs/etape1n_%A_%a.out

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

module purge
module load anaconda3/2023.09-0/none-none
source activate /gpfs/workdir/francoisx/envs/ivae

cd "$SLURM_SUBMIT_DIR"
RACINE=${RACINE:-data/etape1}
SORTIE=${SORTIE:-results/etape1}
TAILLE=${TAILLE:-40}
DERNIER=${DERNIER:-503}
OPTIONS=${OPTIONS:-}

DEBUT=$((SLURM_ARRAY_TASK_ID * 40))
FIN=$((DEBUT + 39))
if [ "$FIN" -gt "$DERNIER" ]; then FIN=$DERNIER; fi

# shellcheck disable=SC2086
seq "$DEBUT" "$FIN" | xargs -P 40 -I{} env SLURM_CPUS_PER_TASK=1 \
    python scripts/etape1.py --racine "$RACINE" --sortie "$SORTIE" --taille-paquet "$TAILLE" $OPTIONS --paquet {}
