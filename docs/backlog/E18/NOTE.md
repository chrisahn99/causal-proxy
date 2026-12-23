# E18 : cacher aussi les voisins

**Réponse.**
1. Oui, la proposition 4 tient : cacher à l'encodeur la paire testée et ses voisins X-X répare la règle calibrée, dans 12 mondes sur 12 à chaque degré.
2. Cacher toute la composante ne fait pas mieux que cacher les voisins (écart de faux liens : -0,1 [-0,4 ; 0,3] et 0,0 [-0,8 ; 0,8]).
3. La réparation n'est pas totale : il reste 4 faux liens de plus qu'avec le vrai H, et LRpS + GES reste meilleur sans connaître le graphe.

24 mondes (12 graines, degrés 0,5 et 1, c = 10, N = 5 000), aucun échec, commit `9ae4df0`, config non modifiée.

| Règle calibrée, moyenne par graphe | Faux liens, degré 0,5 | Faux liens, degré 1 | F1, degré 0,5 | F1, degré 1 |
|---|---|---|---|---|
| paire cachée seule | 58,8 | 89,8 | 0,19 | 0,23 |
| paire + voisins | 6,8 | 5,7 | 0,66 | 0,83 |
| paire + composantes | 6,9 | 5,7 | 0,66 | 0,83 |
| vrai H | 2,8 | 1,9 | 0,82 | 0,93 |
| LRpS + GES | 0,3 | 0,7 | 0,98 | 0,97 |
| sans proxy | 83,3 | 75,0 | 0,13 | 0,25 |

Les graphes n'ont que 7 et 13 vrais liens en moyenne : comparer les faux liens plutôt que le F1.

## Critères fixés avant lecture

- R1, composantes cachées, au plus 1 lien O de plus qu'avec le vrai H : **non atteint** (+1,7 [1,1 ; 2,3] et +1,8 [1,1 ; 2,6]).
- R2, voisins cachés, moins de liens O que la paire seule dans au moins 90 % des mondes : **atteint** (100 %).

## Contrôles ajoutés (`controles/`, autres graines, hors config)

- **Placebo.** Cacher autant de variables, mais non voisines et tirées au hasard, ne répare rien : 88,5 faux liens contre 83,7 pour la paire seule et 4,1 avec les voisins (degré 1, 10 mondes) ; 121,7 contre 114,1 et 6,9 au degré 2. C'est bien la fuite par les voisins, pas le nombre de variables cachées.
- **D'où vient l'écart restant ?** Pas du postérieur, estimé sur 15 000 lignes : avec 195 000 lignes, rien ne change (6,7 contre 6,6 faux liens au degré 0,5). Le test calibré rejette 2,4 à 2,7 % des hypothèses vraies au lieu de 1 %, alors que son erreur en population est nulle. C'est un problème de calibration du test, pas de cible.
- **Limite.** Calcul exact, sans échantillonnage, erreur moyenne sur les paires confondues :

| Enfants par confondeur | Degré | paire seule | + voisins | + autant au hasard |
|---|---|---|---|---|
| 4 | 1 | 0,175 | 0,031 | 0,227 |
| 4 | 2 | 0,248 | 0,113 | 0,325 |
| 10 | 1 | 0,047 | 0,007 | 0,053 |
| 10 | 2 | 0,063 | 0,016 | 0,081 |
| 18 | 2 | 0,039 | 0,010 | 0,048 |

Avec N = 5 000, une erreur au-dessus de 0,036 environ est détectée. Avec 4 enfants et un degré 2, cacher les voisins ne suffit donc plus.

## À ne pas écrire dans l'article

- "Cacher les voisins corrige la règle" sans préciser : au moins une dizaine d'enfants par confondeur, graphe X-X connu.
- Que c'est une méthode : il faut le vrai graphe, celui qu'on cherche. C'est un diagnostic.
