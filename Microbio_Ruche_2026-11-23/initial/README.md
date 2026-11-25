# Études de Paul · reprise et reconstruction des graphes

Pour les commandes à lancer une par une, commencer par `../00_COMMENCER.md`. Cette fiche détaille les expériences et les données à utiliser dans l’analyse ultérieure. Les huit logs de `experiments/paul` ont été lus au commit `1b387b2`. Tous indiquent un code de sortie nul.

| Jeu | Calculs consignés | Configuration historique | Suite prévue |
|---|---:|---|---|
| B03 SERGIO DS1 | 1 + 5 = **6** | `cell_type` ou aucun U, `k=2`, graines 0–2, Fisher-Z à 0.01 avec tiers. Tous les gènes du réseau sont observés. | Compléter PC sur X pour disposer de sept graphes, puis lancer les contrôles sur U, k et PC. |
| G03 GraN-DAG | 1 + 49 = **50** | Une graine, VAE sans U puis PC sur `[X,Z]`, sur chacun des 50 jeux post-non-linéaires. | Obtenir une paire de graphes par jeu en ajoutant PC sur X. |
| P02 Light tunnel, régime de référence | 1 + 2 = **3** | Même jeu de 10 000 lignes, VAE sans U, trois graines. | Ajouter PC sur X, puis traiter séparément les 26 000 lignes du jeu groupé. |

Les journaux `B03-comparaison-2619156.log`, `G03-2509798.log` et `P02-2617453.log` décrivent les extensions de leurs pilotes. Les mentions `skipped` correspondent à des identifiants déjà traités. Aucun des huit journaux suivis n’atteste un job PC sur X seul ou une campagne P02 groupée. Seul l’inventaire sur le cluster dit quels graphes existent encore.

## Reprise des sorties

`b03-baseline` passe d’abord par le calcul PC sur X. Pour chaque configuration d’entraînement, le code retrouve l’identifiant initial via `RunSpec` de Paul. Il vérifie dans les sorties existantes la configuration, le hash des observations, les noms de nœuds, la cohérence entre liste d’arêtes et matrice et la forme des latents. Il copie le résultat exploitable dans le nouveau corpus et calcule l’évaluation sur la référence. S’il manque une pièce requise, il rejoue le pipeline de Paul. Le champ `pack.origin` de `meta.json` vaut `checkout` pour les graphes importés et `calculated` pour les graphes calculés par le kit. Le résultat d’un job provient de `receipts/<étape>.json` ou `receipts/b03-sweep-XX.json` pour un bloc du tableau.

## Variation des paramètres sur B03

| Facteur | Valeurs | Appariement |
|---|---|---|
| U | Type cellulaire, aucune variable, type cellulaire permuté | La permutation globale utilise la graine 94117 et conserve le nombre de cellules de chaque type. Les étiquettes effectivement utilisées sont enregistrées. |
| Dimension k | 1, 2, 4 | Même dimension pour les trois choix de U. |
| Graine du modèle | 0, 1, 2 | Même jeu complet de cellules : la graine mesure la variabilité d’entraînement sur ce jeu. |
| Seuil de Fisher-Z | 0.001, 0.01, 0.05 | Pour chaque représentation, les trois reconstructions utilisent les mêmes lignes et les mêmes latents sauvegardés. |
| Tiers de PC | Avec ou sans la contrainte de niveaux entre observations et latents | Tous les graphes augmentés conservent les observations et les latents. L’évaluation vise les arêtes entre gènes. |

Un bloc Slurm correspond à une combinaison `(U, k, graine)`. Il réutilise le fit à `alpha=0.01` avec tiers, puis applique les autres réglages de PC aux mêmes latents. Le bloc zéro inclut les trois PC sur X. `b03-pilot` anticipe quelques cases de la grille avec la graine zéro. Les 165 configurations comptent les contrôles et les pilotes une seule fois. Pour vérifier un seul bloc avant d’engager toute la grille :

```bash
python "$KIT" lancer b03-sweep --taches 0
python "$KIT" audit
```

## Données pour notre première lecture

`graph.json` porte les noms, types de nœuds et arêtes. Dans `adjacency.csv`, un 1 en `(i,j)` seul code une flèche de `i` vers `j`, et deux 1 symétriques codent une arête sans orientation. `evaluation.json` compare le squelette et les flèches entre observations à la référence de la cohorte. Le score dirigé pénalise une orientation laissée indécise par PC. Le squelette se prête donc à une première comparaison de présence d’arêtes.

`latents.npz` conserve le tableau `Z` dans le dossier du fit. Pour une nouvelle passe de PC, `meta.json` conserve le `fit_id` et l’empreinte du fichier de latents partagé. Le dossier `datasets/<dataset_id>/` contient `truth.csv`, `input.json`, `original_grid.yaml` et, sur B03, `auxiliary_control.csv`. Utiliser les empreintes et l’ordre des variables pour comparer deux sorties d’une même cohorte. Il n’y a pas de latents vrais annotés dans ces trois études pour évaluer directement la précision de `Z` ; le volet `propagation/` fournit un cas où le calcul est possible.

Fisher-Z est la référence linéaire utilisée dans les calculs historiques. Le paramètre `max_k=2` de B03 est transmis au wrapper du projet ; la profondeur effectivement appliquée dépend de la version de causal-learn. Sur P02, le régime change directement certains réglages observés. La comparaison entre `U=regime` et sans U utilise les mêmes 26 000 lignes. Les trois graines de B03 ou P02 partagent les mêmes observations, les 50 jeux de G03 ont chacun leur propre vérité terrain.
