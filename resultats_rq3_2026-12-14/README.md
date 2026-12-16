# RQ3 du 11 au 14 décembre 2026

Ces expériences utilisent des données synthétiques. Le dossier complète les résultats du 3 décembre versionnés dans `resultats_rq3_2026-12-03/`.

| Expérience | Résultats | Code |
|---|---|---|
| Invariance sous cisaillement, Fisher-Z, rangs et KCI | `contrastes/` et rapports des 11 et 12 décembre | `RQ3_Ruche_2026-12-11/` |
| Alignement entre iVAE | `alignement/`, avec le pilote, les 72 mondes de validation et les 120 de confirmation | `rq3_pilote_alignement.py`, `rq3_validation_alignement.py`, `rq3_confirmation_alignement.py` |
| Réintroduction du résidu | `residu/pilote/`, avec 12 mondes, 32 paires qualifiées, les doses et les traces Fisher-Z | `rq3_pilote_residu.py` |
| Comparaison des tests qui basculent | 937 basculements sur 24 563 tests visités avec le latent aligné et le latent cible | `residu/analyse_rejeu.py` |

Les rapports, les feuilles de route et les critères de décision sont dans `rapports/`. Le pilote du résidu reste exploratoire. Les lignes du rejeu partagent des mondes, des encodeurs et des ensembles de conditionnement. Ses statistiques par test sont descriptives.

## Reproduire les statistiques du rejeu

Depuis ce dossier, avec Python 3 et sa bibliothèque standard.

```bash
python residu/analyse_rejeu.py
```

Le script compare `T(Z_A)` et `Z_B` sur les mêmes triplets `(i,j,S)` visités dans les deux parcours. Il rapporte la médiane de la marge au seuil, de la variation absolue de corrélation partielle et de l'écart de projection, ainsi que le sens des écarts par monde.

## Relancer les expériences

Les commandes Slurm de la campagne sont dans `RQ3_Ruche_2026-12-11/README.md`. Les scripts d'alignement et de résidu acceptent le chemin vers ce kit avec `--kit`. Le pilote et la validation lisent les sorties latentes avec `--latents`. Le lanceur de confirmation conserve les chemins Ruche de la campagne.

Les résultats tabulaires et les traces compressées sont versionnés ici. Les archives de latents et les poids restent dans le stockage de calcul. Pour le rejeu local du pilote, l'archive source est `rq3_latents_20261214.tar`. Son empreinte figure dans `residu/`.
