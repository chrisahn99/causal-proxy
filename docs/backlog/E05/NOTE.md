# E05 : les corrections selon la densité X-X

**Réponse.**
1. Oui, ce sont les liens X-X qui cassent la règle calibrée. Avec l'encodeur exact, elle ajoute -0,8 faux lien entre paires sans confondeur commun au degré 0, puis +47,8 au degré 1 et +53,5 au degré 3 (12 mondes sur 12 aux degrés 1 et 3).
2. La casse est presque entière dès le degré 1, elle n'est pas progressive.
3. En entrée complète avec la variance, l'encodeur exact égale le vrai H à toutes les densités (2,8 / 1,0 / 0,1 faux liens). Les proxys appris non : l'iVAE passe de 4,9 à 52,3 puis 56,8.

36 mondes (12 graines, degrés 0, 1 et 3, c = 10, N = 5 000), aucun échec, commit `9ae4df0`, config non modifiée. Les 7 premiers mondes ont tourné avec le code officiel, les 29 autres avec une version accélérée du test Fisher-z (même calcul, vérifié ci-dessous).

## Critères fixés avant lecture

- D1, au degré 0 la règle calibrée est au niveau du vrai H : **presque**. Il reste 4,9 faux liens de plus [3,4 ; 6,5] (9,3 contre 4,3), comme dans E18 : le test calibré rejette un peu trop.
- D2, l'excès croît avec le degré : **atteint de 0 à 1**, puis plateau (les intervalles à 1 et 3 se recouvrent).
- D3, confusion possible avec la qualité du proxy : **confirmée pour les proxys appris**. Le R² de l'analyse factorielle passe de 0,88 à 0,55 entre les degrés 0 et 3, celui de l'encodeur idéal de 0,88 à 0,81 (`qualite_proxys.csv`). Seul l'encodeur exact teste proprement la proposition 4.

## À nuancer

- "Exacte sans liens X-X" ne vaut pas pour la PCA : la règle calibrée laisse 77 paires confondues reliées, contre 114 sans correction.
- Le bras `draw` n'est pas reproductible d'une machine à l'autre : il tire un bruit le long de vecteurs propres dont le signe dépend de la machine. Sur 1 116 lignes recalculées ailleurs, 44 diffèrent, toutes dans `draw`. Les autres bras sont identiques.
- LRpS + GES reste devant tous les proxys appris (0,0 / 1,1 / 2,3 faux liens).
- Au degré 0 il n'y a aucun vrai lien : le F1 n'a pas de sens, compter les faux liens.
