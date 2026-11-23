# PC sur les observations seules — B03, G03, P02

Copier ce dossier à la racine du pipeline, à côté de B03_ruche, G03_ruche,
P02_ruche et src. Les dossiers précédents doivent conserver leurs données,
leurs références et leurs manifests YAML. Aucune nouvelle donnée fournie ici.

Le script réutilise le chargeur et le wrapper PC du pipeline installé.
Il ne lance aucun entraînement, ne calcule aucun latent et ne transmet aucun
auxiliaire à PC. B03 charge 2700 x 100, G03 les 50 jeux de 1000 x 10, P02 le
jeu reference de 10000 x 20 (pas le mélange de régimes).

Même prétraitement que précédemment (standardisation), mêmes observations,
alpha 0.01 et Fisher-Z. max_k=2 transmis pour B03 ; None/auto pour G03/P02.
Comme dans le wrapper précédent, l'application effective de max_k dépend de
causal-learn : ce n'est pas une garantie de profondeur ou de durée.
Pas de tiers : les tiers précédents séparaient les latents et les observations,
et il n'y a ici aucun latent. Pas besoin de trois graines : PC stable + Fisher-Z
sur les mêmes données et le même ordre ne comporte pas d'entraînement aléatoire.

Sur Ruche, depuis la racine du dépôt :

```bash
conda activate microbio
python PC_only_ruche/run_pc_only.py --study all --dry-run
sbatch --job-name=B03-PC --output=B03-PC-%j.log PC_only_ruche/submit_cpu.slurm --study B03
sbatch --job-name=G03-PC --output=G03-PC-%j.log PC_only_ruche/submit_cpu.slurm --study G03
sbatch --job-name=P02-PC --output=P02-PC-%j.log PC_only_ruche/submit_cpu.slurm --study P02
```

Ces trois jobs peuvent fonctionner en parallèle, leurs sorties sont séparées.
Ne pas lancer deux jobs pour la même étude sur les mêmes sorties.
Le dry-run charge et contrôle les données/références ; il n'exécute pas PC.
Le script Slurm transmet bien tous les arguments via "$@".

Les résultats et l'évaluation sont écrits automatiquement :

```
PC_only_ruche/results/<ETUDE>/graphs/<dataset_id>/<run_id>/
    graph.json
    adjacency.csv
    meta.json
    evaluation.json
PC_only_ruche/results/<ETUDE>/summary.csv
```

Les sorties précédentes B03/G03/P02 ne sont pas modifiées. Les succès déjà
présents pour cette baseline sont réutilisés. Chaque run est identifié par
un hash des données, référence, paramètres, variables et versions de dépendances.
Un résultat avec status failed est réessayé à la prochaine exécution.

Évaluation identique aux expériences précédentes : précision/rappel/F1 du
squelette et des flèches, les arêtes non orientées étant des orientations
manquantes. Le score dirigé n'est pas corrigé de l'équivalence de Markov.
Ne pas attribuer toutes les orientations manquantes à un échec du modèle.

Comparer les 50 résultats G03 par jeu aux résultats VAE+PC et calculer une
moyenne par jeu, sans compter plusieurs fois les logs de relance. B03/P02 :
comparer cette baseline déterministe à chacune des graines VAE/iVAE.

Validation locale : syntaxe Python/Bash et contrôle du calcul des scores.
PC complet non exécuté localement ; à valider dans l'environnement microbio
du cluster. API vérifiée sur le code fourni dans 2026-ivae-main, version
installée sur Ruche non inspectée. 2 CPU, 8 Go et 2 h sont des plafonds initiaux.
