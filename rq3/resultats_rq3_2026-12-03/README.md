# Résultats Microbio RQ3 — 3 décembre 2026

- `grille_initiale/10_variables` et `30_variables` : 20 mondes, 4 120 graphes, trois contrôles. Les sous-archives contiennent les résultats détaillés, les graphes vrais, les modèles et les comparaisons.
- `variantes/` : variance fixe et U mélangé, puis observations non linéaires. 20 mondes par variante et 8 000 entraînements au total. Regarder d'abord `resume_apparie_par_monde.csv` ; le CSV détaillé donne un graphe par modèle.
- `leakage/` : diagnostic, tableaux de validation et scripts.
- `figures/` : figures prêtes pour les diapositives.
- `demo/` : mini-expérience chaleur/glaces/piscine, données de synthèse du résultat (NPZ), code et figures.

## Utiliser le dépôt

Les deux ZIP de grille_initiale contiennent les résultats synthétiques originaux. Depuis ce dossier, lancer la commande suivante pour restaurer les vingt tables de référence nécessaires aux variantes et au diagnostic. Elle préserve les fichiers existants et signale tout conflit.

    python scripts/prepare_grid.py

Le pilote et le lanceur du kit Ruche initial se trouvent dans scripts/. Installer les dépendances du projet et rendre le module cei_ivae de la racine accessible. Sous Linux, pour rejouer uniquement le pilote des deux variantes avec l’environnement actif, utiliser les commandes suivantes.

    bash variantes/drive.sh pilot
    python variantes/report.py pilot

Pour les autres scripts sous Linux, ajouter le dossier scripts du pilote et le src du dépôt au chemin des imports Python.

    export PYTHONPATH="$PWD/scripts:$PWD/../../src${PYTHONPATH:+:$PYTHONPATH}"
    python scripts/rq3_ruche.py linear --task 0 --models 1 --epochs 1 --out work/smoke

Ce dernier appel est un test de lancement. Les résultats publiés correspondent au protocole complet. Lancer les scripts de figures, de démonstration et d’analyse dans une copie, car plusieurs réécrivent leurs sorties.
