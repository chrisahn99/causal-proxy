# Rapport expérimental Microbio

**Avancement depuis le compte rendu du 20 novembre 2026**  
État des résultats au 26 novembre 2026

## Question et principaux résultats

On cherche à savoir quand une variable auxiliaire U aide l’iVAE à estimer des facteurs cachés et quand ces estimations aident ensuite PC à retrouver les liens entre variables observées. Les essais de cette semaine couvrent trois étapes. Sur B03 et G03, on a comparé les reconstructions avec et sans latents. Sur une chaîne simulée, on a isolé l’effet de la position d’une erreur. Avec le générateur de Chris, on a comparé les vrais facteurs cachés, des facteurs artificiellement bruités et des facteurs réellement appris.

**Résultats principaux.** Le F1 reste autour de 15 % sur B03 et passe de 83,8 % à 74,1 % sur G03 quand on passe de PC seul à VAE + PC. Sur la chaîne simulée, bruiter le médiateur crée une fausse arête bien plus souvent que bruiter l’extrémité, à qualité globale de récupération égale dans le pilote. Dans la simulation de Chris, les vrais facteurs améliorent le F1 de 0,804 à 0,944, tandis que les facteurs appris donnent 0,582 en moyenne à k = 2. Le lien entre les erreurs de l’encodeur et les tests de PC qui font disparaître les arêtes reste à établir.

## 1. B03 / SERGIO — Ajout de latents et rôle du type cellulaire

**Protocole.** Le jeu DS1 comporte 2 700 cellules, 100 gènes et un graphe de référence de 258 arêtes. Le type cellulaire a été reconstitué à partir des neuf blocs de 300 cellules. On a repris les six reconstructions existantes sur Ruche et complété la comparaison par PC sur les observations seules. Les six reconstructions utilisent deux latents, trois graines pour le VAE sans U et trois graines pour l’iVAE avec le type cellulaire. PC utilise Fisher‑Z à 1 %. Les contraintes par niveaux sont actives dans les configurations avec latents. Les 100 gènes sont observés sur ce jeu.

| Entrée de PC | Graine | Arêtes correctes | Hors référence | Manquantes | Précision | Rappel | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Variables observées | — | 172 | 1 857 | 86 | 8,5 % | 66,7 % | 15,0 % |
| Variables observées + latents du VAE | 0 | 65 | 564 | 193 | 10,3 % | 25,2 % | 14,7 % |
| Variables observées + latents du VAE | 1 | 66 | 573 | 192 | 10,3 % | 25,6 % | 14,7 % |
| Variables observées + latents du VAE | 2 | 68 | 574 | 190 | 10,6 % | 26,4 % | 15,1 % |
| Variables observées + latents de l’iVAE | 0 | 63 | 570 | 195 | 10,0 % | 24,4 % | 14,1 % |
| Variables observées + latents de l’iVAE | 1 | 73 | 602 | 185 | 10,8 % | 28,3 % | 15,6 % |
| Variables observées + latents de l’iVAE | 2 | 65 | 554 | 193 | 10,5 % | 25,2 % | 14,8 % |

**Lecture.** Les graphes obtenus avec latents sont moins denses. La précision augmente légèrement et le rappel chute. L’iVAE dépasse le VAE sur une graine sur trois. Le recouvrement de Jaccard entre PC seul et les configurations avec latents est compris entre 0,30 et 0,33 sur les arêtes prédites, contre 0,88 à 0,92 entre les trois graines du VAE. Les scores portent sur le squelette entre gènes. Cette expérience renseigne sur le graphe entre gènes et laisse ouverte la question de la récupération de vrais facteurs cachés.

## 2. G03 / GraN-DAG — Comparaison appariée sans auxiliaire

**Protocole.** On dispose de 50 jeux synthétiques post-non-linéaires, chacun avec 1 000 observations, 10 variables et son propre graphe de référence. Chaque jeu a été traité avec PC sur les 10 variables puis avec PC sur les mêmes variables et deux latents appris par un VAE sans U. Les deux configurations utilisent Fisher‑Z à 1 %. La configuration avec VAE active aussi les contraintes par niveaux. Les résultats mesurent donc la différence entre les deux pipelines testés. L’évaluation porte sur les arêtes entre les 10 variables d’origine.

| Configuration | Arêtes correctes / jeu | Hors référence / jeu | Manquantes / jeu | Précision moyenne | Rappel moyen | F1 moyen |
|---|---:|---:|---:|---:|---:|---:|
| PC seul | 7,58 | 0,54 | 2,66 | 93,8 % | 76,9 % | 83,8 % |
| VAE + PC | 6,12 | 0,28 | 4,12 | 95,1 % | 62,3 % | 74,1 % |

Le F1 baisse sur 36 jeux, reste identique sur 11 et augmente sur 3. Dans ces trois cas, les deux pipelines retrouvent les mêmes arêtes correctes et le gain vient de la suppression d’arêtes hors référence.

| Jeu | F1 PC seul | F1 VAE + PC | Arêtes correctes dans les deux cas | Arêtes hors référence avant → après |
|---|---:|---:|---:|---:|
| G03_12 | 55,6 % | 58,8 % | 5 | 1 → 0 |
| G03_39 | 77,8 % | 82,4 % | 7 | 1 → 0 |
| G03_28 | 70,0 % | 77,8 % | 7 | 2 → 0 |

**État de P02.** L’inventaire confirme trois reconstructions VAE + PC sans auxiliaire sur le régime de référence du tunnel lumineux, avec 10 000 observations et 20 variables. Les sorties de comparaison avec PC seul et les résultats du jeu groupé utilisant le régime expérimental comme U restent à confirmer.

## 3. Propagation contrôlée — Bruit sur le médiateur ou sur l’extrémité

**Protocole.** On simule une chaîne linéaire gaussienne Z₁ → Z₂ → Z₃. Après la simulation, on donne à PC les coordonnées exactes, ou on ajoute une erreur indépendante à la coordonnée Z₂ ou Z₃. Le bruit ajouté a une variance égale à 25 % de la variance de la coordonnée touchée pour les résultats ci-dessous. Les deux versions bruitées du pilote ont la même MCC en population, environ 0,965. La MCC désigne la moyenne des corrélations absolues entre les vrais facteurs et les coordonnées correspondantes. Ce protocole contrôle directement l’erreur de représentation et ne comporte aucun entraînement de VAE. Les tableaux comptent les graphes dans lesquels PC garde à tort l’arête directe Z₁–Z₃.

### Pilote avec trois graines et 27 graphes

Les deux coefficients de la chaîne valent 1. Les tailles d’échantillon sont emboîtées au sein d’une graine. PC utilise Fisher‑Z au seuil de 5 %.

| Observations | Latents exacts | Bruit sur Z₂ | Bruit sur Z₃ |
|---:|---:|---:|---:|
| 100 | 1/3 | 1/3 | 0/3 |
| 500 | 0/3 | 3/3 | 0/3 |
| 2 000 | 1/3 | 3/3 | 0/3 |

### Grille complète avec 32 graines par structure

Les 96 tâches ont produit **13 824 graphes**. La grille fait varier la structure, la force des liens, la taille d’échantillon et le type de perturbation, avec Fisher‑Z aux seuils de 1 % et 5 %. Le tableau présente la comparaison à **2 000 observations, au seuil de 5 %**, sur les coordonnées brutes. Les arêtes de la chaîne ont des coefficients de 0,4 ou 1. Dans le collider Z₁ → Z₂ ← Z₃, Z₂ est un effet commun et Z₃ est une source.

| Structure | Force des liens | Latents exacts | Bruit sur Z₂ | Bruit sur Z₃ |
|---|---|---:|---:|---:|
| Chaîne à 3 nœuds | Faible | 0/32 | 11/32 | 0/32 |
| Chaîne à 3 nœuds | Forte | 0/32 | 32/32 | 0/32 |
| Chaîne intégrée à un graphe à 8 nœuds | Faible | 0/32 | 5/32 | 0/32 |
| Chaîne intégrée à un graphe à 8 nœuds | Forte | 0/32 | 32/32 | 0/32 |
| Collider à 3 nœuds | Faible | 4/32 | 4/32 | 3/32 |
| Collider à 3 nœuds | Forte | 4/32 | 4/32 | 3/32 |

**Mécanisme.** Dans la chaîne à liens forts, la corrélation partielle entre les extrémités conditionnellement à la coordonnée du milieu vaut environ 0,218 en population quand le milieu est bruité. Elle vaut zéro avec le vrai médiateur ou lorsque seule l’extrémité est bruitée. Dans le collider, les extrémités sont indépendantes marginalement dans le modèle simulé, ce qui permet à PC de les séparer sans conditionner sur le milieu. La figure étudie une arête précise, y compris dans le graphe à huit nœuds.

## 4. Facteurs appris — Simulation avec le générateur de Chris

**Protocole.** Quatre simulations utilisent chacune six variables observées, deux facteurs cachés racines et huit environnements. Chaque facteur caché influence trois variables observées. Le vrai environnement module la moyenne et la variance des facteurs. Sur 6 000 individus simulés par jeu, l’encodeur est entraîné sur 1 800 individus issus de plusieurs environnements. Dans l’environnement de référence, 160 individus servent à calibrer la comparaison avec le bruit artificiel et 400 autres servent à faire tourner PC. Les tests utilisent Fisher‑Z, aux seuils de 1 % et 5 %. Les vrais facteurs sont réservés aux contrôles et à l’évaluation.

On teste l’environnement vrai, l’environnement regroupé en deux modalités, un lot aléatoire indépendant et un VAE sans auxiliaire. Chaque configuration est entraînée avec 1, 2 et 4 latents. Les 16 tâches ont produit **48 entraînements et 144 graphes**, références incluses. La cible est le **squelette formé par les arêtes directes entre les six variables observées**. À k = 2, on compare aussi à un bruit indépendant calibré sur un échantillon distinct pour approcher les corrélations des facteurs appris avec les vrais facteurs.

### Comparaison principale au seuil de 5 %

| Entrée de PC | Reconstructions | Arêtes correctes | Hors référence | Manquantes | F1 moyen |
|---|---:|---:|---:|---:|---:|
| Observations seules | 4 | 4,00 | 1,50 | 0,50 | 0,804 |
| Observations + vrais facteurs | 4 | 4,00 | 0,00 | 0,50 | 0,944 |
| Observations + vrais facteurs avec bruit indépendant calibré | 16 | 4,00 | 1,50 | 0,50 | 0,804 |
| Observations + facteurs appris, k = 2 | 16 | 2,19 | 0,56 | 2,31 | 0,582 |

Les deux dernières lignes couvrent les mêmes quatre simulations pour chacun des quatre choix d’auxiliaire. Les corrélations des facteurs bruités et appris sont appariées en calibration et peuvent différer sur les 400 individus réservés à PC. Avec les vrais facteurs, PC retrouve le squelette exact sur **2 simulations sur 4**. Avec les facteurs appris en donnant le vrai environnement et k = 2, il le retrouve sur **0 sur 4**, aux deux seuils testés. Avec les vrais facteurs, les deux autres simulations ont chacune une arête manquante et zéro fausse arête.

### Résultats par configuration

Chaque case est une moyenne sur quatre simulations, au seuil de 5 % pour le F1. La MCC moyenne les corrélations de Pearson absolues entre facteurs appariés. À k = 1, elle porte sur un seul facteur apparié. À k = 4, elle ignore deux coordonnées estimées supplémentaires. Les MCC entre dimensions différentes ont donc des périmètres différents.

| Auxiliaire | F1 à k=1 | F1 à k=2 | F1 à k=4 | MCC à k=1 | MCC à k=2 | MCC à k=4 |
|---|---:|---:|---:|---:|---:|---:|
| Environnement vrai | 0,679 | 0,593 | 0,514 | 0,655 | 0,485 | 0,559 |
| Environnement regroupé | 0,626 | 0,502 | 0,339 | 0,656 | 0,524 | 0,553 |
| Lot aléatoire indépendant | 0,718 | 0,629 | 0,543 | 0,661 | 0,528 | 0,543 |
| Aucun auxiliaire | 0,676 | 0,604 | 0,533 | 0,654 | 0,548 | 0,560 |

**Lecture.** Les facteurs appris et les facteurs artificiellement bruités produisent des profils d’erreurs différents. Avec les facteurs appris, PC prédit moins d’arêtes hors référence et perd davantage d’arêtes correctes. Sur ces quatre simulations, le vrai environnement ne montre pas d’avantage de F1 à k = 2. Les scores portent sur une petite série de simulations. À environnement fixé, les latents inférés sont calculés à partir des (X) eux-mêmes, ce qui peut modifier les dépendances sur lesquelles PC s’appuie.

## 5. Lien avec le rapport sur les auxiliaires et suite expérimentale

La chaîne illustre la propagation d’une erreur vers un test d’indépendance de PC, discutée en section 3.3 du rapport du 24 novembre. La comparaison entre vrais facteurs et facteurs appris reprend la question de la section 7.3, dans le cas où les facteurs cachés sont des causes communes des variables observées. La section 7.1 propose ensuite de relier ces erreurs au choix de U et de vérifier si des signaux mesurables sans connaître le graphe permettent d’anticiper les erreurs.

Le prochain test proposé part des **vraies arêtes que PC retrouve avec les facteurs exacts puis perd avec les facteurs appris**. Pour chaque arête, retrouver le test qui a provoqué sa suppression, puis recalculer ce test sur les mêmes individus avec le même ensemble de conditionnement, en échangeant facteurs exacts, bruités et appris. Cela permet de distinguer un changement de résultat du test d’un changement dans les tests que PC finit par effectuer. On pourra ensuite comparer le vrai U, le lot indépendant et l’absence de U sur ces mêmes arêtes. Une augmentation de l’échantillon réservé à PC permettrait aussi de vérifier que le contrôle avec les vrais facteurs est reproductible. La comparaison à un test d’indépendance non paramétrique, comme KCI, reste à faire.

## Sources et conventions

- Compte rendu du 20 novembre et rapport *Auxiliary Variables Make or Break iVAE Discovery* du 24 novembre 2026, sections 3.3, 7.1 et 7.3.
- Les tableaux proviennent des archives Ruche `premiers_resultats_20261125T174323623945Z.zip`, `G03_resultats.tar.gz` et `math_grilles_completes.tar.gz`.
- Les protocoles du kit Ruche figurent dans `initial/README.md` et `propagation/README.md`. Branche `experiments/paul` au commit `1b387b2` pour l’historique des premiers calculs. Branche `experiments/chris` au commit `23fa9a9dc7fc248367e7402e96f5336ab7daac8e` pour le générateur, l’iVAE et le wrapper PC repris par le kit.
- Les F1 agrégés sont des moyennes des F1 individuels. Les arêtes de squelette sont comptées indépendamment de leur orientation. Les tailles d’échantillon et seuils indiqués correspondent à la population et au réglage effectivement évalués dans chaque tableau.
