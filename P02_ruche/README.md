# P02 — Light tunnel, CPU sur Ruche

Bundle autonome à copier à la racine du pipeline contenant `src/cei_ivae`.
Réutilise l'environnement Conda `microbio` des expériences B03/G03, sans nouvelle dépendance.

## Données et protocole

Source fournie : dossier P02/lt_interventions_standard_v1 et matrice ref.txt.
Documentation officielle : https://github.com/juangamella/causal-chamber/tree/main/datasets/lt_interventions_standard_v1
Article : Gamella, Peters et Bühlmann (2025), https://doi.org/10.1038/s42256-024-00964-x
Données originales sous CC BY 4.0. Les CSV préparés sont des transformations de ces données.

Pilote par défaut : uniform_reference, 10 000 lignes, 20 variables non constantes.
Les 18 paramètres constants parmi les 38 nœuds du graphe fourni sont exclus.
Métadonnées timestamp/config/counter/flag/intervention et camera/v_board/v_reg exclues.
Pas de sélection par les arêtes de référence, pas de mélange de régimes dans ce pilote.
Standardisation uniquement, aucun sous-échantillonnage ni jitter.
Sans auxiliaire : VAE + PC sur observations et 2 latents, comme G03.
La référence fournie est interprétée ligne source -> colonne cible : 57 arêtes sur
38 nœuds, dont 39 entre les 20 nœuds retenus. Les paramètres exclus sont constants
dans les expériences retenues. Référence jamais utilisée pour l'apprentissage.
La matrice originale est conservée dans data/reference_original.csv.

Mode --pooled EXPLORATOIRE : 26 000 lignes, 17 régimes (référence + changements
RGB/polariseurs/l_ij). Régime catégoriel reconstruit à partir du nom du fichier,
utilisé comme auxiliaire de l'iVAE, jamais comme nœud du graphe. Les interventions
sur les réglages des capteurs sont exclues pour conserver les paramètres constants.
Tous les échantillons sont conservés : le régime de référence a 10 000 lignes,
les 16 autres ont 1 000 lignes chacun. Aucun équilibrage.
Attention : le régime modifie directement les variables observées. Les hypothèses
d'identifiabilité iVAE ne sont pas établies ici. PC n'exploite pas les cibles
d'intervention et le mélange peut introduire des dépendances supplémentaires.
Ce mode ne reproduit pas UT-IGSP ni les résultats causaux de l'article.
La comparaison all/none se fait sur le même CSV pooled ; comparer directement
reference et pooled confondrait effet de l'auxiliaire, taille et distribution.

Grilles : 2 latents, hidden_dim 32, 2 couches, maximum 120 epochs, patience 15,
batch 128, lr 0.005, Fisher-Z, alpha 0.01, tiers actifs, max_k auto comme G03.
Fisher-Z est une baseline linéaire ; les relations physiques peuvent être non linéaires.
Relations presque déterministes possibles : inspecter meta.json si Fisher-Z échoue.

## Installation et pilote

Depuis un terminal local, transférer P02_ruche.zip vers Ruche avec votre outil
habituel (WinSCP/scp) dans /gpfs/workdir/chevalierp/microbio/.
Ne pas transférer le PDF ni les CSV originaux : les données nécessaires sont incluses.

Sur Ruche :

```bash
cd /gpfs/workdir/chevalierp/microbio
unzip -n P02_ruche.zip
conda activate microbio
which python
python -c 'import cei_ivae, torch, causallearn; print("Environment OK")'
python P02_ruche/run_cpu.py --dry-run
sbatch P02_ruche/submit_cpu.slurm
squeue -u "$USER"
```

Le Python attendu est /gpfs/users/chevalierp/.conda/envs/microbio/bin/python.
Si conda n'est pas initialisé dans le shell, faire d'abord
`source /gpfs/users/chevalierp/.conda/etc/profile.d/conda.sh`.
Soumettre depuis la racine du pipeline : l'environnement activé est hérité du shell.
cpu_med, 2 CPU, 8 Go, plafond 2 heures ; aucun GPU. Ces plafonds ne sont pas
des mesures de coût P02. Les comparaisons demandent 3 ou 6 runs séquentiels :
après mesure du pilote, augmenter si nécessaire la durée avec --time.

Suivi, en remplaçant JOBID par l'identifiant renvoyé par sbatch :

```bash
tail -f P02-JOBID.log
sacct -j JOBID --format=JobID,State,Elapsed,MaxRSS,ExitCode
```

## Après succès du pilote

Référence sur trois graines, sans auxiliaire (3 configurations, graine 0 réutilisée) :

```bash
python P02_ruche/run_cpu.py --compare --dry-run
sbatch P02_ruche/submit_cpu.slurm --compare
```

Pilote exploratoire avec régime auxiliaire (1 configuration, graine 0) :

```bash
python P02_ruche/run_cpu.py --pooled --dry-run
sbatch P02_ruche/submit_cpu.slurm --pooled
```

Puis comparaison avec/sans auxiliaire sur les mêmes données pooled et trois
graines (6 configurations, le pilote pooled réussi est réutilisé) :

```bash
python P02_ruche/run_cpu.py --pooled --compare --dry-run
sbatch P02_ruche/submit_cpu.slurm --pooled --compare
```

Attendre la fin de chaque job avant le suivant : ledger et sorties partagés.
Un dry-run contrôle chargement/rôles/grille, pas l'entraînement ni PC.

## Résultats et conservation

`P02_ruche/results/graphs/<dataset_id>/<run_id>/` contient graph.json,
adjacency.csv, latents.npz, meta.json et evaluation.json après succès.
L'évaluation est automatique à la fin du job ; relance :

```bash
python P02_ruche/evaluate.py
cat P02_ruche/results/summary.csv
find P02_ruche/results -name evaluation.json
```

summary.csv contient une ligne par run réussi. Les paramètres complets restent
dans meta.json. Scores skeleton et directed séparés ; latents exclus.
Les liens non orientés comptent pour le squelette uniquement. Les orientations
non résolues sont pénalisées dans directed : ce n'est pas une comparaison CPDAG.
Les résultats sont ignorés par le .gitignore du bundle : les archiver explicitement.

Après la fin des jobs :

```bash
tar -czf P02_results.tar.gz P02_ruche/results
```

Télécharger cette archive et les logs pour conserver les expériences hors cluster.

## Validation locale

CSV contrôlés : dimensions, valeurs numériques finies sur les 38 variables,
constantes, identifiants uniques et noms de colonnes ; hashes des 17 fichiers
sources et de ref.txt dans data/validation.json. Sources locales non comparées
octet par octet à un téléchargement officiel. Syntaxe Python et Bash vérifiée.
API reprise du ZIP 2026-ivae-main fourni, comme B03/G03 ; version distante non
inspectée. Entraînement complet non exécuté localement (PyTorch indisponible).
