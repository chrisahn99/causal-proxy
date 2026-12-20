# Microbio RQ3 · Feuille de route et décisions GO / NO-GO

## Où nous en sommes

**On peut écrire dès maintenant une section RQ3 du papier Microbio. Pour un papier autonome, il reste à établir la pertinence du mécanisme entre entraînements, puis à la confirmer sur des graphes réservés.** Le lot principal montre qu’une transformation inversible des latents appris peut changer fortement le squelette. Sur 40 petits graphes, KCI ramène le désaccord moyen sous le cisaillement étudié d’environ 0,55 à 0,053. Avec les latents iVAE natifs, le gain de F1 par rapport à Fisher-Z reste incertain, et le déficit face à PC sur (X) seul persiste à test identique. [Rapport du 12 décembre](https://chatgpt.com/library?file_id=libfile_0741bbf3cc8881918475bc76a889f2f1&account_id=personal)

**Question centrale.** Dans quelle mesure une reparamétrisation inversible, ajustée pour rapprocher deux latents issus d’entraînements ordinaires, reproduit-elle les différences observées entre leurs graphes ?

```mermaid
flowchart TD
    A["Acquis : résultat contrôlé, section Microbio possible"] --> B["P1 : pilote d’alignement sur 8 mondes"]
    B --> C{"Contrôles valides et assez de paires alignables ?"}
    C -->|Non| D["Corriger le protocole ou limiter la conclusion au cisaillement"]
    C -->|Oui| E["P2 : évaluation appariée sur les mondes restants"]
    E --> F{"Rapprochement des graphes et basculements répétés ?"}
    F -->|Oui| G["Rédiger le papier de diagnostic et confirmer sur de nouveaux graphes"]
    F -->|"Effet faible et estimation précise"| H["Confirmer la limite observée"]
    F -->|"Estimation imprécise"| I["Ajuster l’effectif selon l’incertitude"]
    G --> J{"Réplication et apport distinct établis ?"}
    H --> J
    J -->|Oui| K["GO pour une soumission autonome"]
    J -->|Non| L["Limiter la portée et intégrer le résultat au papier Microbio"]
    K --> M{"Robustesse et gain de justesse sur Z natif ?"}
    M -->|Non| N["Papier de diagnostic"]
    M -->|Oui| O["Diagnostic avec recommandation de test"]
```

## P1 · Pilote de faisabilité sur 8 mondes

- **Données.** Choisir deux mondes par couple famille-dimension parmi les graphes ER et à niveaux, à 10 et 30 variables. Réutiliser les fichiers `main/latents/*.npz` et leurs blocs `iVAE_cal`, `iVAE` et `X`. Comparer les graines d’iVAE à l’intérieur d’un même jeu de données. Récupérer les fichiers depuis Ruche s’il manque la sauvegarde locale. Le premier pilote Fisher-Z se fait sur PC.
- **Alignement.** Ajuster les transformations sur la calibration. Comparer un alignement affine inversible à une famille non linéaire inversible de faible complexité, par exemple un cisaillement triangulaire polynomial sur des axes préalablement alignés. Employer la validation croisée interne à la calibration pour qualifier les paires et choisir les réglages. Garder les lignes de reconstruction pour l’évaluation finale. Rapporter le (R^2) bidirectionnel sur ces lignes et garder toutes les paires dans le dénominateur de couverture.
- **Contrôles.** Une transformation affine inversible doit laisser Fisher-Z inchangé à la tolérance numérique près. Un cisaillement connu doit pouvoir être retrouvé dans la famille choisie et reproduire son effet lorsque celui-ci existe. Une transformation témoin d’amplitude comparable, indépendante du latent cible, vérifie que se rapprocher du graphe cible n’arrive pas aussi souvent par simple perturbation.
- **GO technique proposé.** Les contrôles passent et, dans au moins quatre des huit mondes, on trouve une paire dont le (R^2) moyen sur les coordonnées standardisées atteint 0,80 dans chacun des deux sens en validation croisée. Ce seuil est une convention de travail. Publier la couverture par famille, par dimension et selon des seuils voisins.
- **NO-GO technique.** Si un contrôle échoue, corriger la chaîne de calcul. Si les alignements se généralisent mal, estimer leur couverture ou changer une fois la famille de transformations sur le pilote. Une faible couverture limite la portée du test. Elle ne permet pas de conclure que les coordonnées jouent un rôle négligeable.

## P2 · Expérience centrale sur les mondes restants

**Calcul.** Pour chaque paire, sur les mêmes lignes, former (G_A=PC(Z_A)), (G_T=PC(T(Z_A))) et (G_B=PC(Z_B)). Garder (X), le seuil, la profondeur de PC et le test fixes à l’intérieur de chaque contraste. Rejouer les tests des arêtes qui basculent avec le même ensemble de conditionnement. Comparer ensuite Fisher-Z, les rangs et KCI sur un sous-ensemble apparié. Commencer par Fisher-Z. Réserver Ruche au passage à l’échelle qui en a besoin, en particulier KCI.

**Mesure principale.** Calculer (Delta=D_J(G_A,G_B)-D_J(G_T,G_B)). Une valeur positive indique que le graphe transformé se rapproche du graphe cible. Mesurer aussi la fraction des **mêmes ajouts et retraits d’arêtes** reproduits, et la précision de cette reproduction face à la transformation témoin. Rapporter le rappel et le F1 face au vrai squelette. Agréger paires, graines et jeux de données au sein de chaque monde avant de rééchantillonner les mondes. Les huit mondes du pilote servent au développement. Les 72 restants forment l’évaluation principale de l’alignement au sein de la campagne existante.

| Décision | Signe à chercher | Action |
|---|---|---|
| **GO diagnostic positif** | Sur les paires qualifiées, gain moyen (Delta) d’au moins **0,10** sur l’échelle de Jaccard, borne basse de l’IC apparié à 95 % au-dessus de zéro, et meilleure reproduction des mêmes ajouts et retraits que le témoin. La couverture suffit pour le régime revendiqué. | Rédiger l’article et figer le protocole avant la confirmation. |
| **GO diagnostic de portée limitée** | Alignements fiables et bonne couverture dans le régime visé. La borne haute de l’IC de (Delta) est **sous 0,10**, malgré des contrôles positifs réussis. | Confirmer sur des mondes réservés. La conclusion porte sur la faible contribution des transformations testées dans ce régime. |
| **En attente** | Incertitude trop grande pour distinguer un effet utile d’un effet faible, ou effet concentré dans une seule strate. | Dimensionner la confirmation à partir de la variabilité entre mondes, ou restreindre la conclusion à la strate concernée. |
| **NO-GO pour l’affirmation générale** | Couverture trop faible, rapprochement comparable au témoin, ou basculements mal reproduits. | Conserver le résultat contrôlé et documenter la limite. Il peut déjà soutenir une section Microbio. |

Les seuils sont des **propositions de décision scientifique**, à consigner après le pilote et avant de consulter les résultats des 72 mondes restants. Fixer aussi le contraste principal, les strates et la couverture minimale à revendiquer. Publier effets et intervalles, même si les seuils ne sont pas atteints.

## P3 · Quand a-t-on de quoi soumettre ?

1. **Dès maintenant : section pour le papier Microbio.** Le contrôle causal de la manipulation, la réplication sur les latents appris et la comparaison des tests sont déjà disponibles. Le dossier permet de rédiger la motivation, le protocole et les résultats actuels.
2. **Après P2 : brouillon complet d’un papier RQ3.** Si l’expérience répond clairement à la question sur les entraînements ordinaires, rédiger le récit autour de l’effet observé ou de sa limite mesurée. Garder séparés la réponse sous cisaillement imposé et le résultat entre entraînements.
3. **Après P3 : GO pour viser une soumission autonome.** Confirmer le contraste fixé sur de nouveaux graphes à hubs et modulaires, avec vérité terrain, et établir en une phrase l’apport distinct face aux travaux sur l’identifiabilité iVAE et les tests d’indépendance. Si l’effet varie par famille, le papier doit refléter cette limite. L’apport candidat est l’analyse appariée des changements de coordonnées **entre entraînements** et de leur propagation jusqu’au squelette. [iVAE](https://proceedings.mlr.press/v108/khemakhem20a.html) · [KCI](https://proceedings.mlr.press/r9/zhang11b.html) · [PC sur rangs](https://jmlr.org/papers/v14/harris13a.html)
4. **Recommandation de test, si les résultats la justifient.** En plus de la stabilité, demander un gain de F1 natif d’au moins **3 points** face au meilleur des comparateurs (X) seul présélectionnés, un intervalle apparié du gain au-dessus de zéro et une borne basse de l’écart de rappel au-dessus de **-5 points**. Pour la stabilité, reprendre le repère de **30 % de réduction relative de (D_J)** face à Fisher-Z quand le désaccord de référence est non nul. Répliquer ces gains sur des mondes réservés. Une recommandation empirique de KCI reste une contribution de diagnostic appliqué. Un papier de méthode demanderait un apport méthodologique distinct.

**Prochain envoi.** Vérifier les fichiers latents, figer les huit mondes du pilote et produire une figure par paire avec l’alignement hors échantillon, (Delta) et les basculements reproduits. Les graphes à hubs et modulaires sont réservés à la confirmation. Le kit Ruche fournit les simulations et les latents de départ. Le protocole d’alignement reste à implémenter.

**Périmètre RQ3.** Les contrastes portent sur le choix des coordonnées à données et encodeur fixes dans chaque comparaison. Les corrections de fuite, l’estimation de la confusion résiduelle et la prédiction de qualité sans vérité terrain relèvent des autres axes. [Feuille de route initiale, §§5–6](https://chatgpt.com/library?file_id=libfile_32f5e0d4dae48191a73b519f2dc5e409&account_id=personal) · [Kit Ruche](https://chatgpt.com/library?file_id=libfile_a45899795b9081918b882b9b1a575f3e&account_id=personal)
