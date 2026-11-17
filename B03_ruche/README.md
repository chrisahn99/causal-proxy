# B03 SERGIO — lancement CPU sur Ruche

## Contenu et validation

Les fichiers donnees.txt et reference.txt ont été comparés aux CSV officiels SERGIO DS1 : contenu identique après normalisation des fins de ligne. Données transposées : 2700 cellules, 100 gènes; référence : 258 interactions. Les noms gene_0 à gene_99 correspondent exactement aux identifiants de la référence. Les originaux ne sont pas modifiés.

Source : https://github.com/PayamDiba/SERGIO/tree/master/data_sets/De-noised_100G_9T_300cPerT_4_DS1

cell_type est déduit des neuf blocs successifs de 300 cellules selon la convention documentée de SERGIO. Ce sont des étiquettes reconstruites depuis l'ordre des colonnes, pas des métadonnées fournies séparément. La référence est réservée à l'évaluation.

Standardisation uniquement : aucune CLR, aucun filtrage de prévalence, aucun sous-échantillonnage des gènes. Tous les régulateurs du réseau restent observés : ce pilote ne constitue pas une expérience de confondeurs volontairement masqués.

## Sur Ruche

Copier le dossier B03_ruche à la racine du dépôt contenant scripts/run_graph_grid.py et src/cei_ivae. Activer l'environnement Python du pipeline (Python 3.10 à 3.12). Le dépôt doit être installé dans cet environnement, par exemple avec python -m pip install -e . si nécessaire. Ne pas réinstaller l'environnement OSSMTSFM.

Depuis la racine du dépôt :

```bash
python B03_ruche/run_cpu.py --dry-run
sbatch B03_ruche/submit_cpu.slurm
squeue -u "$USER"
```

Le script utilise les options Slurm par défaut de votre compte. Ajouter vos options CPU habituelles --partition et/ou --account si Ruche les exige; elles ne sont pas connues ici. Aucun GPU demandé. L'environnement actif est hérité par le job; si votre configuration Ruche exige des modules/une activation dans le job, ajouter vos lignes habituelles avant command -v python dans submit_cpu.slurm.

Ressources de départ : 2 CPU, 8 Go RAM, limite 2 h. Ce sont des plafonds de pilote, pas une mesure des besoins. Lire B03-JOBID.log et, si disponible, sacct -j JOBID --format=JobID,State,Elapsed,MaxRSS,ExitCode.

## Résultats

B03_ruche/results/graphs/<dataset>/<run>/ contient graph.json, adjacency.csv, latents.npz, meta.json et evaluation.json. Le ledger conserve aussi les échecs. L'évaluation est lancée automatiquement après la reconstruction; pour la relancer :

```bash
python B03_ruche/evaluate.py
```

Les scores skeleton évaluent les connexions sans orientation; directed évalue uniquement les flèches prédites et compte les orientations non résolues comme absentes. Ce dernier score n'est pas un score d'équivalence de CPDAG. Les variables latentes sont exclues des deux comparaisons.

## Après le pilote

compare_cpu.yaml prépare six configurations : all/none x trois graines, où none est un VAE sans auxiliaire (pas un PC sur les seules observations). Après mesure du premier coût, lancer dans une allocation CPU :

```bash
python B03_ruche/run_cpu.py --compare
python B03_ruche/evaluate.py
```

Les résultats réussis déjà présents sont réutilisés. Ne pas lancer plusieurs jobs simultanés sur ces mêmes sorties.

## Limites de validation

Adapté à l'API du ZIP 2026-ivae-main fourni. La version effectivement installée sur Ruche n'a pas été inspectée. Données et syntaxe Python vérifiées localement; entraînement complet non exécuté ici (PyTorch absent de l'environnement local de validation). Le dry-run charge et contrôle les données mais ne teste pas l'entraînement ni PC.

Pilote : deux latents, un seed, fisherz, alpha 0.01. max_k=2 est transmis au wrapper du dépôt; son application effective dépend de la version causal-learn installée et ne doit pas être considérée comme une garantie de durée. SERGIO est non linéaire : fisherz est une baseline linéaire. Les scores mesurent le résultat; ils ne garantissent ni identification causale ni récupération exacte du réseau.
