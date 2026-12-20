# Microbio · RQ3 · Récupération de H et dépendance résiduelle

Expériences du 19 décembre 2026 pour la branche `experiments/paul` du dépôt `2026-ivae`. Base testée `ff54586d02fa01692b7bfb40b421be21b7077f0c`. Ce dossier ajoute une étude indépendante. Il importe le générateur et l’iVAE de `resultats_rq3_2026-12-14/RQ3_Ruche_2026-12-11`, plus les alignements du pilote. Garder cette arborescence. Aucune donnée patient.

## Résultat principal

À récupération linéaire de H fixée, le lien entre le résidu de Z et X change radicalement la qualité du squelette. Sur 48 nouveaux mondes à 300 lignes, la réorientation commune fait passer le F1 de 0,350 à 0,831. Différence appariée de +0,481, intervalle bootstrap à 95 % [0,453, 0,509]. Les 48 moyennes par monde augmentent. Même direction sur les 80 mondes archivés. Le R² moyen des nouveaux iVAE est 0,371. L’écart maximal de R² par cause après réorientation est 5,11 × 10⁻¹⁵. Une seconde mesure du même H, sans toucher à Z, donne 0,827.

**Limite.** Ces deux contrôles nécessitent la simulation. Une seule vue et H inconnu ne suffisent pas pour les appliquer. Le R² quantifie la prédiction de H par une sonde linéaire gelée. Le F1 évalue uniquement le squelette direct X–X. Une hausse de F1 ne valide ni les orientations ni un ajustement causal sur patients.

| Méthode | Archive 300 | Archive 1 200 | Nouveaux 300 | Nouveaux 1 200 |
|---|---:|---:|---:|---:|
| PC sur X | 0,789 | 0,760 | 0,733 | 0,723 |
| PC avec H | 0,954 | 0,983 | 0,932 | 0,972 |
| iVAE imposé | 0,357 | 0,341 | 0,350 | 0,348 |
| Vote de trois iVAE | 0,363 | 0,346 | 0,353 | 0,355 |
| Latents comme nœuds candidats | 0,498 | 0,560 | 0,485 | 0,541 |
| Réorientation avec H | 0,870 | 0,811 | 0,831 | 0,793 |
| Projection iVAE à 50 % | 0,814 | 0,768 | 0,768 | 0,752 |
| Projection ACP à 50 % | 0,801 | 0,751 | 0,761 | 0,728 |
| Correction par variance postérieure | — | — | 0,682 | 0,679 |

La projection pondérée à 50 % est un comparateur exploratoire. Son gain face à X à 300 lignes est de +0,0345 [0,0138, 0,0558] sur les nouveaux mondes. Son gain face à l’ACP pondérée est de +0,0067 [−0,0059, 0,0187]. Sur l’archive à 1 200 lignes, l’intervalle du gain face à X contient zéro. Ne pas choisir un poids universel à partir de ces résultats. Les poids intermédiaires ne donnent aucune garantie de calibration des tests.

## Lancer depuis ce dossier

Les tableaux condensés sont dans `reference/`. Le ZIP de livraison contient les CSV détaillés dans `tables/` et les 48 jeux simulés avec les latents et variances dans `cache_fresh/`, hors Git. Aucun poids de réseau n’est nécessaire pour les rejouer. Python 3.12.16 et NumPy 2.2.6 suffisent pour recalculer les tableaux et les squelettes avec le cache. L’entraînement requiert en plus PyTorch, SciPy et PyYAML. Versions de référence dans `requirements.txt`. Exécuter dans un environnement isolé.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python run.py --workers 4 --crosscheck
```

La dernière commande simule les 48 mondes et entraîne 144 iVAE sur CPU puis exécute toutes les analyses du nouveau lot. Les caches sont réutilisés si leur signature correspond. Choisir un autre dossier pour un entraînement indépendant. Les valeurs d’un nouvel entraînement peuvent varier avec la plateforme. Pour la livraison décompressée, remplacer KIT par le chemin du dossier extrait.

```bash
python run.py --tables-only --out "KIT/tables"
python run.py --from-cache --cache "KIT/cache_fresh" --out work --workers 4
```

La première commande régénère les agrégats à côté des lignes détaillées. La seconde rejoue les expériences du nouveau lot sans entraînement. Ajouter `--crosscheck` pour comparer à l’implémentation SVD de référence (SciPy). Pour inclure les 80 anciens mondes, utiliser aussi l’archive d’origine de 148 531 200 octets, non redistribuée.

```bash
python run.py --from-cache --cache "KIT/cache_fresh" --archive "CHEMIN/rq3_latents_20261214.tar" --out work_full --workers 4 --crosscheck
```

SHA-256 de l’archive attendue `63513aa883744086d2a9b1d796a4f8c25eb45a855091793d04476d752b4ca3ec`. Le lecteur vérifie l’empreinte et n’ouvre que les 240 fichiers de la partie main. La réserve historique est exclue. Les mondes neufs utilisent des graines distinctes de la réserve, de 3100 à 3111 dans chacune des quatre strates. Les deux tailles de test sont imbriquées. Les effets sont appariés par monde, avec 5 000 rééchantillonnages stratifiés. Ne pas traiter les réseaux, les tests du graphe ou les lignes comme des mondes.

## Comment lire les sorties

- `PROTOCOL.md` fixe le contraste principal. `TWIN_PROTOCOL.md` et `EXPLORATION.md` séparent les contrôles ajoutés des analyses initiales. Aucun enregistrement externe.
- `train.py` reprend la recette de l’équipe, conserve les moyennes et variances postérieures et mesure la MSE entre X standardisé et le décodage de la moyenne. `study.py` vérifie les entrées. `pc.py` regroupe le calcul de Fisher, les projections et le vote.
- Dans `fresh/` ou `archive/`, `graphs.csv` contient une ligne par graphe, avec R² ou MSE quand ils sont mesurés. `stability.csv` compare les trois réseaux par la distance de Jaccard moyenne et leurs erreurs communes. `checks.csv` contient les dérives de moments et de R². Les suffixes `_rot` indiquent la réorientation des résidus dans l’espace des lignes. `external` correspond à H plus un bruit gaussien indépendant.
- `summarize.py` vérifie les effectifs et les 32 comparaisons historiques puis écrit `worlds.csv`, `strata.csv`, `summary.csv` et `audit.json`. Quand `reference` est renseigné, chaque valeur est la méthode moins sa référence. Les bornes low et high sont les quantiles 2,5 % et 97,5 % des moyennes rééchantillonnées. Les comptes positive et negative portent sur le signe numérique, même pour les erreurs. Aucun ajustement pour multiplicité.
- `twin.py` conserve H et Z individu par individu et resimule X avec un bruit neuf. Les lignes `*_change` comparent la seconde vue à la première. `coupling.py` fait varier la corrélation des innovations. `fixed.py` fixe X et modifie uniquement le moment croisé résiduel parmi les moments du second ordre. Ces deux trajets répondent à des questions voisines par des interventions distinctes.
- `weight.py` fait varier la fraction du terme projeté retirée à XᵀX, y compris les témoins aléatoire et de degrés de liberté. `variance` dans le calcul principal ajoute la diagonale des variances postérieures moyennes à la covariance empirique de Z. Ce calcul reprend la piste de Xavier, avec les modèles et les mondes du présent travail.
- `replay.py` confronte aux traces historiques chaque requête commune, la dose de moitié et les extrémités. `query_extra` et `extra` comptent les excursions sur des décisions ou adjacences concordantes aux deux extrémités. La fraction moyenne donne le même poids à chaque monde. `crosscheck.py` compare 480 squelettes entiers au code SVD du dépôt.
- Les comparaisons opérationnelles utilisent toujours le même X de test. L’apprentissage est indépendant du test mais l’encodage réutilise chaque observation. La seconde vue indépendante change explicitement cette dernière propriété. Ce n’est pas un simple découpage entre entraînement et test.

## Interprétation et limites

Écrire Z = F + E avec F la projection sur [1,H]. La réorientation conserve F et EᵀE, y compris entre réseaux. Elle change XᵀE. Le Gram résiduel qui pilote Fisher est XᵀX − XᵀZ(ZᵀZ)⁻¹ZᵀX après centrage. Si l’on remplace E par tE + √(1 − t²)E₀, avec E₀ orthogonal à [1,H,X,Z] et de même Gram que E, le terme XᵀE est multiplié exactement par t. Les autres blocs du Gram de [1,H,X,Z] sont conservés. Le coefficient t diffère du poids de projection testé dans `weight.py`.

Le mécanisme peut produire une fausse arête sans changement de R². Pour H et trois bruits indépendants normaux standard, prendre X₁ = H + ε₁ et X₂ = ε₂. Les deux proxys Z = X₁ + X₂ + ε₃ et Z′ = H + √3 ε₃ ont chacun R² = 1/4 pour H. Pourtant Corr(X₁,X₂ | Z) = −1/√3 et Corr(X₁,X₂ | Z′) = 0. Une vérification figure dans les tests.

Ces mondes sont linéaires, gaussiens en environnement de test, avec trois causes latentes et quatre enfants directs par cause. Les résultats renseignent sur la dépendance résiduelle au sein d’une observation. Ils n’identifient pas à eux seuls la fuite d’une paire précise, ne reproduisent pas le protocole leave-pair-out et ne tranchent pas la validité biologique. La prochaine épreuve utile est un générateur indépendant avec témoins sans confusion et mécanismes non linéaires. Le poids et les seuils doivent être fixés avant l’observation des nouvelles vérités terrain.

## Repères

[Kalisch et Bühlmann, 2007](https://jmlr.org/papers/v8/kalisch07a.html), [Colombo et Maathuis, 2014](https://jmlr.org/papers/v15/colombo14a.html), [Khemakhem et al., 2020](https://proceedings.mlr.press/v108/khemakhem20a.html). Ces articles documentent les fondements de PC, PC-stable et iVAE. Les chiffres ci-dessus proviennent des calculs de ce dossier. Le protocole et le code ont été produits avec l’aide de l’IA.
