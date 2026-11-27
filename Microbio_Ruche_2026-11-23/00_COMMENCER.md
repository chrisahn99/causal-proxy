# Microbio sur Ruche · reprise du 23 novembre 2026

**Commence par B03.** Paul a déjà obtenu six graphes sur les 100 gènes de SERGIO. Il manque une comparaison documentée avec PC appliqué aux seuls gènes sur les mêmes 2 700 cellules. La première commande de calcul complète cette comparaison. Le deuxième pilote fait varier l’endroit où on introduit une erreur dans une chaîne causale connue. À ce stade, on peut déjà discuter des résultats ensemble.

## 1. Transférer et ouvrir le kit

Depuis PowerShell sur le PC, si le ZIP est dans Téléchargements et que l’alias SSH habituel est `ruch-paul` :

```powershell
scp "$HOME\Downloads\Microbio_Ruche_2026-11-23.zip" ruch-paul:~/
ssh ruch-paul
```

Sur Ruche, exécute les lignes suivantes dans le même terminal. `MICROBIO_REPO` reprend le chemin imprimé dans les journaux des anciens jobs. Si ton checkout historique est ailleurs, adapte **cette première ligne**. Utilise le checkout où se trouvent les anciens répertoires `B03_ruche/results`, `G03_ruche/results` et `P02_ruche/results` lorsqu’ils existent.

```bash
export MICROBIO_REPO=/gpfs/workdir/chevalierp/microbio/2026-ivae
cd "$MICROBIO_REPO"
export MICROBIO_RUNS="$(dirname "$MICROBIO_REPO")/resultats_microbio_20261123"
unzip -n "$HOME/Microbio_Ruche_2026-11-23.zip" -d "$(dirname "$MICROBIO_REPO")"
export KIT="$(dirname "$MICROBIO_REPO")/Microbio_Ruche_2026-11-23/ruche.py"
source activate microbio
python "$KIT" audit
python "$KIT" preparer
python "$KIT" verifier
```

`audit` distingue les dossiers de résultats présents des succès consignés dans les logs. `preparer` vérifie les empreintes des 53 matrices publiques et recopie uniquement les CSV absents dans les dossiers `data` du checkout. Si une matrice existe avec un contenu différent, la commande indique son chemin. `verifier` vérifie ensuite les versions, les entrées, l’accès à `sbatch` et fait réellement tourner PC sur un collider à trois variables dont les flèches sont connues. Les comptes rendus du prévol sont dans `$MICROBIO_RUNS`. Pour reprendre dans un nouveau terminal, réactive `microbio` et redéfinis `MICROBIO_REPO`, `MICROBIO_RUNS` et `KIT`.

## 2. Premiers résultats à récupérer

```bash
python "$KIT" lancer b03-baseline
```

**Attendu sur B03 : sept graphes.** Un graphe PC sur les seules observations et six graphes avec les latents, obtenus avec `cell_type` ou sans auxiliaire, pour les graines 0, 1 et 2, à `k=2` et `alpha=0.01`. Le kit récupère les sorties historiques exploitables et refait les configurations nécessaires. Le log de Paul mesure 10 min 28 s pour son premier entraînement avec PC et 39 min 03 s pour les cinq configurations suivantes. La durée de cette reprise dépend donc de l’état des sorties sur le cluster. Pour discuter de B03 immédiatement, lance `python "$KIT" partager --volet b03`.

```bash
python "$KIT" lancer math-pilot
python "$KIT" partager
```

**Attendu pour le pilote mathématique : 27 graphes dans trois dossiers.** Chaque graine sert aux trois conditions et aux trois tailles d’échantillon. Les conditions sont les vrais latents, un bruit sur le médiateur et un bruit sur la feuille. Le ZIP `premiers_resultats_….zip` créé par `partager` contient les graphes disponibles, leurs paramètres, leurs références et les tests du pilote mathématique. La commande en affiche le chemin complet. Tu peux déjà t’arrêter là pour notre première discussion.

Pour rapatrier le ZIP, depuis PowerShell sur ton PC, recopie le **chemin exact** affiché à la place de `/chemin/affiché.zip` :

```powershell
scp "ruch-paul:/chemin/affiché.zip" .
```

## 3. Élargir les expériences, une commande à la fois

| Ordre | Commande sur Ruche | Question expérimentale et volume |
|---|---|---|
| 1 | `python "$KIT" lancer b03-pilot` | Sur B03, que change le réglage de PC à latents fixés ? Que donne un `cell_type` permuté ? Première extension avant la grille. |
| 2 | `python "$KIT" lancer g03-baseline` | Ajouter PC sur X aux 50 jeux G03 déjà testés avec VAE + PC. Jusqu’à 50 paires sur des petits graphes de 10 variables. |
| 3 | `python "$KIT" lancer p02-baseline` | Compléter le régime de référence par PC sur X face aux trois graines historiques. Quatre graphes sur les mêmes 10 000 lignes. |
| 4 | `python "$KIT" lancer p02-pooled` | Comparer sur le même jeu groupé PC sur X, VAE et iVAE utilisant le régime. Sept graphes attendus. |
| 5 | `python "$KIT" lancer math-sweep --taches 0-2` | Répétition courte sur une chaîne, un collider et un graphe à huit nœuds. Même code et mêmes fichiers que la future grille. |
| 6 | `python "$KIT" lancer math-learned --taches 0` | Premier bloc avec iVAE réellement entraîné. Trois valeurs de `k`, échantillon réservé pour PC. |
| 7 | `python "$KIT" lancer math-sweep` | 96 tâches × 144 graphes. Tester la géométrie de l’erreur, la force des liens, la taille d’échantillon et le seuil des tests. |
| 8 | `python "$KIT" lancer b03-sweep` | 27 représentations partagées par six réglages PC. Au total sur B03 : 162 configurations augmentées et trois PC sur X, pilotes compris. |
| 9 | `python "$KIT" lancer math-learned` | Quatre graines et quatre choix de `U`, avec `k=1,2,4`. Cela représente 48 entraînements sur le simulateur de Chris. |

Les étapes courtes des lignes 5 et 6 occupent les mêmes indices que les tableaux complets. Une relance reconnaît les tâches mathématiques déjà terminées. Les volumes B03 comptent des configurations distinctes, y compris celles déjà lancées. Le jeu `P02_pooled` mélange des régimes d’intervention : la comparaison `U`/sans `U` doit se faire à l’intérieur de ce jeu. Les résultats des graphes B03 et P02 portent sur les variables observées.

## 4. Lire les sorties et reprendre un job

| Emplacement sous `$MICROBIO_RUNS` | Ce qu’on y retrouve |
|---|---|
| `initial/index.csv`, `initial/audit.json` | Inventaire des reconstructions individuelles. Relancer `python "$KIT" audit` pour le rafraîchir après un tableau de jobs ou une interruption. |
| `initial/corpus/<cohorte>/graphs/` | Un dossier par jeu et reconstruction. Graphe, paramètres, évaluation individuelle et latents pour les entraînements. |
| `initial/corpus/<cohorte>/datasets/` | Ordre des variables, référence et informations sur l’entrée associée. |
| `propagation/pilot/`, `propagation/sweep/`, `propagation/learned/` | Un dossier par tâche, avec les différents graphes regroupés. Relier `graphs.jsonl`, `representations.jsonl` et `worlds.jsonl` via leurs identifiants. `ci.jsonl.gz` contient les tests d’indépendance interrogés pendant PC. |
| `logs/`, `retours/` | Journaux Slurm par job ou indice et ZIP compacts produits par `partager`. |

`lancer` affiche la commande `sbatch`, utilise `cpu_med`, soumet le job et attend sa fin. Pour détacher un gros tableau et récupérer la main, ajoute `--detacher`. Si ton allocation demande un compte, définis `MICROBIO_ACCOUNT`, ou `MICROBIO_PARTITION` pour une autre partition. Les durées demandées à Slurm sont des plafonds. Les tâches mathématiques utilisent un CPU chacune, celles des études initiales deux. Au plus quatre tâches du même tableau s’exécutent à la fois par défaut.

```bash
python "$KIT" lancer b03-sweep --simuler
squeue -u "$USER"
# Remplacer 123456 par l’identifiant réellement imprimé par sbatch.
sacct -j 123456 --format=JobID,State,Elapsed,MaxRSS,ExitCode
# Exemple si seuls les indices 2 et 5 du tableau ont échoué.
python "$KIT" lancer b03-sweep --taches 2,5 --simultanes 2 --temps 10:00:00
```

Une tâche avec un dossier `complete.json` vérifiable a fini son calcul mathématique. Un job soumis ou présent dans `squeue` est encore en cours ou en attente. Si le code scientifique ou le protocole change, donne à `MICROBIO_RUNS` un nouveau nom pour conserver des séries comparables. Les procédures détaillées et les conventions des sorties sont dans `initial/README.md` et `propagation/README.md`.

## Autre checkout

Si `B03_ruche/configs` est absent, cherche d’abord le checkout utilisé dans le log `B03-comparaison-2619156.log`. Un dossier `results` ne figure généralement pas dans Git. Si tu as uniquement le dépôt et aucun ancien résultat sur le cluster, tu peux créer un checkout séparé depuis ton clone. Les expériences pourront régénérer les graphes à partir des CSV du ZIP.

```bash
git fetch origin experiments/paul
git worktree add --detach ../paul-microbio-1b387b2 1b387b2d567ed706a867b4fab4d4595bbbbb99ee
export MICROBIO_REPO="$(cd ../paul-microbio-1b387b2 && pwd)"
cd "$MICROBIO_REPO"
python "$KIT" preparer
python "$KIT" verifier
python "$KIT" audit
```
