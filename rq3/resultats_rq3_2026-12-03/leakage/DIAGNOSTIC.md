# RQ3 Microbio · Diagnostic du leakage

## Question

À qualité de récupération des vraies causes cachées comparable, le score de leakage informe-t-il sur les erreurs du squelette estimé par PC ? Analyse exploratoire des 20 mondes du kit RQ3_Ruche, 100 entraînements VAE et 100 iVAE par monde.

## Ce qui est mesuré

Le R² de récupération prédit chacune des trois causes H à partir du bloc Z. Le leakage mesure l’inverse : pour une paire Xᵢ, Xⱼ, moyenne par coordonnée de Z de l’augmentation du R² lorsqu’on prédit Z avec H + (Xᵢ, Xⱼ), plutôt qu’avec H seul. Moyenne sur un maximum de 30 vraies arêtes et 30 non-arêtes, avec les mêmes paires dans chaque monde. Ces R² descriptifs sont ajustés sur les lignes utilisées pour PC. Le score de leakage nécessite H et les vraies arêtes pour ses deux sous-scores. La moyenne des R² par coordonnée n’est pas invariante à une rotation quelconque des latents.

## Résultats

- VAE/iVAE : leakage moyen sur les vraies arêtes ≈ 0,105 / 0,101. Oracle à bruit indépendant au R² cible de 0,70 : ≈ 0,002. Ce contrôle illustre l’échelle de fuite, sans être exactement apparié sur le R² par cause. Un appariement à 0,05 par cause avec les trois oracles bruités ne couvre que 3 des 20 mondes.
- Au sein de chaque monde et famille, on centre les prédicteurs et la cible SHD (faux positifs + faux négatifs). Ridge standardisée, alpha=1, un monde entier laissé de côté à chaque pli. RMSE des écarts au SHD moyen : 2,18 avec les trois R² ; 2,04 avec les deux scores de leakage seuls ; 2,25 en combinant les cinq. Le modèle combiné n’est meilleur que dans 10 mondes sur 20. Ce test prédit des écarts internes au monde et à la famille, pas le SHD absolu d’un nouveau monde. Résultat descriptif pour ce modèle et cette grille.
- Sensibilité : si la validation est faite séparément par dimension, les RMSE (R² seuls / leakage seul / combiné) sont 1,61 / 1,60 / 1,62 à 10 variables, et 2,77 / 2,42 / 3,18 à 30 variables.
- Paires de même monde et famille, écart de R² ≤ 0,05 pour chacune des causes : dans le quart supérieur des écarts de leakage sur les non-arêtes, le modèle le plus fuyant a en moyenne +0,67 erreur à 30 variables, contre ≈ 0 à 10 variables. Une partie de l’écart est potentiellement liée aux petits écarts restants de R². Les paires réutilisent les mêmes modèles et ne sont pas indépendantes.

**Conclusion pour la diapo :** le score sépare les proxies appris du contrôle bruité et montre un signal descriptif, mais n’améliore pas de façon robuste le diagnostic au-delà des R² dans la validation testée. Cela ne réfute pas le mécanisme de leakage.

**Test suivant :** dans un SCM gaussien, tenir fixe la qualité de récupération en population et remplacer progressivement un bruit indépendant du proxy par une innovation de X, de même variance et indépendante de H. Sur les mêmes mondes et observations, suivre les corrélations partielles ciblées puis les erreurs de PC. Comparer à une innovation d’une autre variable, de même variance, pour tester si la position de la fuite compte. C’est une manipulation contrôlée, distincte du diagnostic observationnel ci-dessus.

## Reproduire

Extraire le ZIP des résultats complets RQ3 comme dossier `results/`. Placer les scripts et CSV de ce paquet dans un dossier frère `leakage/`. Avec numpy, pandas, scipy, scikit-learn et matplotlib : `python leakage/analyse.py`, `python leakage/sensitivity.py`, puis `python leakage/figure.py`. Pas d’entraînement nécessaire.
