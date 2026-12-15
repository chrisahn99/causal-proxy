# Projet iVAE : récapitulatif du lancement à la RQ1 (présentation du 3 décembre 2026)

Version texte de la présentation faite à Fabrice Popineau et Arpan le 3 décembre 2026 (10 slides).

## 1. Point de départ (5 novembre, lancement avec LUSIS)

- **Le besoin :** le microbiote intestinal est corrélé à certaines maladies ; on veut des liens de cause à effet, pas des corrélations.
- **La difficulté :** des causes cachées (alimentation, inflammation...) agissent sur beaucoup d'espèces à la fois et créent de faux liens.
- **L'outil proposé :** un iVAE (autoencodeur variationnel identifiable) pour estimer ces causes cachées, puis un algorithme de découverte causale (PC). Calculs sur le mésocentre Ruche.

## 2. Recentrage (mi-novembre)

Pipeline étudié : X, u (données observées et variable auxiliaire) → iVAE (estime les causes cachées H par un proxy ẑ) → PC (teste les indépendances en tenant compte de ẑ) → graphe des liens causaux entre variables observées.

L'objectif est devenu un article de recherche. On travaille sur données simulées, où l'on connaît le vrai graphe ; les données LUSIS sont mises de côté pour l'instant. Le 20 novembre, Chris a demandé de clarifier les idées, de faire une revue de littérature et de réfléchir au rôle de u. Décision : cartographier d'abord les situations où ce pipeline bat des méthodes plus simples.

## 3. Étape 1 (20-26 novembre) : l'iVAE n'aide qu'en confusion dense, et y reste loin d'une méthode simple

| Méthode (qualité du graphe, F1) | Confusion dense | Confusion parcimonieuse |
|---|---|---|
| PC seul | 0,34 | 0,88 |
| FCI | 0,27 | 0,83 |
| iVAE + PC | 0,45 | 0,83 |
| LRpS + PC (rang faible + parcimonie) | 0,95 | 0,87 |
| Vrai H, pris en compte dans chaque test | 0,97 | 0,98 |

Graphes aléatoires de 30 variables, mécanismes linéaires, 45 jeux de données par case, simulations sur Ruche. En confusion dense, l'iVAE gagne 0,11 de F1 sur PC seul, mais LRpS fait bien mieux. En confusion parcimonieuse, il fait un peu moins bien que PC seul. La dernière ligne montre que le problème vient du proxy.

## 4. Ce que l'étape 1 a appris : le problème n'est pas là où on l'attendait

- **u n'est pas le levier :** gain de F1 sur PC seul de +0,08 avec le vrai environnement, +0,06 avec des groupes tirés au hasard ; passer de 2 à 10 environnements ne change rien de net.
- **L'usage de ẑ compte :** même avec le vrai H, F1 de 0,58 s'il est ajouté comme variable du graphe, 0,97 s'il est pris en compte dans chaque test.
- **Bien identifier ne suffit pas :** des latents bien identifiés ne garantissent pas un bon graphe.

Ces constats ont réorienté le projet : plutôt que de chercher la meilleure variable u, chercher les mécanismes par lesquels un proxy imparfait trompe PC.

## 5. Diagnostic (26-27 novembre) : deux mécanismes, quatre questions de recherche

- **M1, confusion résiduelle :** ẑ ne capte qu'une partie de H, le reste continue de créer de faux liens.
- **M2, fuite :** ẑ est calculé à partir des variables testées elles-mêmes.
- **RQ1 (Xavier) :** les faux liens augmentent-ils avec N, à qualité de proxy fixée ?
- **RQ2 :** un encodeur qui ne voit pas la paire testée évite-t-il la fuite ?
- **RQ3 :** iVAE, VAE et ACP donnent-ils le même graphe à qualité égale ?
- **RQ4 :** peut-on diagnostiquer le problème sans connaître la vérité ?

## 6. Résultats RQ1 au 3 décembre

1. **Plus de données, plus de faux liens :** proxy à 95 % : 2 % de faux liens à N = 1 000, 40 % à N = 20 000. Le lien parasite est fixe, mais le test devient plus sensible.
2. **Une règle et une correction :** 1 - R² < 2,6 / (s√N) ; 4 fois plus de données exigent un proxy qui rate 2 fois moins. Corriger la covariance de l'erreur du proxy fait passer de 41 % à 0,6 % de faux liens, sans perte de vraies arêtes (98 %). Baisser α ou passer à FCI ne suffit pas.
3. **Avec un vrai iVAE, la fuite domine :** moins d'un faux lien par graphe avec un proxy bruité, 32 à 52 avec l'iVAE. À qualité comparable, l'iVAE crée 30 à 70 fois plus de faux liens et efface 25 à 40 % des vraies arêtes.

## 7. La suite prévue le 3 décembre

- Tester la correction avec un vrai iVAE (variance a posteriori). Fait le 10 décembre : voir `rapports/RQ1_update_12dec_EN.pdf`.
- Expliquer l'écart d'un facteur 4 entre théorie et observation. Fait : idem.
- Formaliser le résultat théorique ; cas non linéaire, puis données semi-réelles de microbiote.
- IJCAI 2027 : résumé le 4 janvier, article le 11 janvier (dates d'un site agrégateur, à confirmer).
