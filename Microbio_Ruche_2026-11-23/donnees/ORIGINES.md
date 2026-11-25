# Matrices réutilisées

Le ZIP contient les CSV préparés pour les premiers jobs de Paul. Leur nom, empreinte SHA-256 et taille figurent dans `inventaire.json`. Les annotations, manifestes et graphes de référence sont ceux des dossiers `B03_ruche`, `G03_ruche` et `P02_ruche` du checkout de Paul.

| Cohorte | Matrices | Origine et préparation |
|---|---:|---|
| B03 | 1 | SERGIO DS1, 2 700 cellules × 100 gènes. Expression débruitée transposée au format cellules × gènes. `cell_type` provient des neuf blocs successifs de 300 cellules dans l’ordre SERGIO. [Données SERGIO](https://github.com/PayamDiba/SERGIO/tree/master/data_sets/De-noised_100G_9T_300cPerT_4_DS1) |
| G03 | 50 | GraN-DAG, 50 jeux post-non-linéaires, chacun de 1 000 lignes × 10 variables sans U annoté. Tables CSV issues des tableaux NPY de l’étude, ordre des colonnes conservé. [Dépôt GraN-DAG](https://github.com/kurowasan/GraN-DAG) |
| P02 | 2 | J. L. Gamella et collègues, Causal Chambers, light tunnel `lt_interventions_standard_v1`, données sous CC BY 4.0. Sélection des 20 variables et conversion en deux CSV par Paul. Le régime de référence est disponible seul et inclus dans le jeu groupé à 17 régimes. [Données](https://github.com/juangamella/causal-chamber/tree/main/datasets/lt_interventions_standard_v1) · [Article](https://doi.org/10.1038/s42256-024-00964-x) · [Licence des données P02](https://creativecommons.org/licenses/by/4.0/) |

Les deux branches locales consultées sont `experiments/paul` au commit `1b387b2d567ed706a867b4fab4d4595bbbbb99ee` et `experiments/chris` au commit `23fa9a9dc7fc248367e7402e96f5336ab7daac8e`. Les fichiers de calcul et d’entrée suivis dans le checkout de Paul sont référencés par empreinte dans `../sources.json`. Le sous-dossier `propagation/chris_src` embarque les modules de Chris utilisés par le volet mathématique, ce qui permet d’exécuter les deux branches dans le même lot de jobs.
