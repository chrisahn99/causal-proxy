# Microbio RQ3 · Feuille de route après confirmation

14 décembre 2026

## Décision actuelle

**Commencer le manuscrit de diagnostic. Concentrer les prochains calculs sur le mécanisme des désaccords entre entraînements et sur deux objections précises.** Le cisaillement imposé révèle une forte sensibilité de Fisher-Z aux coordonnées. Les alignements appris entre deux iVAE, malgré une bonne couverture hors échantillon, expliquent peu leurs désaccords de squelette dans les régimes étudiés.

| Expérience | Mondes avec au moins une paire bien alignée hors échantillon | Gain de proximité de Jaccard, moyenne [IC 95 %] | Basculements reproduits |
|---|---:|---:|---:|
| Validation ER et à niveaux, 10 ou 30 variables | 71/72 | -0,0006 [-0,0026 à +0,0013] | 14/1 492, témoin 29 |
| Confirmation à hubs et modulaires, 10 ou 30 variables | 118/120 | -0,0012 [-0,0034 à +0,0009] | 18/2 445, témoin 45 |

Un gain positif signifie que le squelette transformé se rapproche du squelette cible. Les intervalles sont calculés par monde. Les basculements sont des occurrences cumulées et peuvent partager un monde ou un entraînement. Le seuil d’effet utile fixé était +0,10. Dans les deux campagnes, les bornes hautes par strate restent sous ce seuil.

**Vérification faite après la confirmation.** Certains alignements étaient affines, ce qui conserve par construction les décisions Fisher-Z à rang et calcul numérique identiques. J’ai recalculé les moyennes descriptives en imposant l’alignement triangulaire à toutes les paires déjà qualifiées. Le gain moyen par paire reste près de zéro (+0,00009 en validation et -0,00012 en confirmation). Le modèle triangulaire reproduit 26 et 41 basculements, respectivement, contre 29 et 45 pour le témoin. Cette analyse de sensibilité réutilise les mêmes paires.

Sources expérimentales · [Rapport du 12 décembre](https://chatgpt.com/library?file_id=libfile_0741bbf3cc8881918475bc76a889f2f1&account_id=personal) · [Critères initiaux](https://chatgpt.com/library?file_id=libfile_fd8719a3bea08191900398e2464b78cf&account_id=personal). Les bilans et CSV de validation et de confirmation sont archivés sur le PC. L’empreinte SHA-256 de l’archive des latents correspond à celle de Ruche et l’archive contient 365 fichiers .npz.

## 1. Priorité scientifique · Identifier les décisions qui basculent

**Question.** Quand deux blocs latents sont proches après alignement, les changements d’arêtes viennent-ils surtout de décisions déjà proches du seuil, ou de changements plus substantiels dans la géométrie du conditionnement ?

1. Reprendre 12 mondes de validation, stratifiés entre les quatre combinaisons famille-dimension. Garder mêmes lignes, mêmes variables observées et mêmes réglages PC. Recalculer les traces de \(Z_A\), \(T(Z_A)\) et \(Z_B\). Pour chaque paire de variables et chaque ensemble de conditionnement observé dans l’un des parcours, rejouer **la même requête** sur les trois blocs. Distinguer la première divergence directe des requêtes explorées différemment ensuite.
2. À requête fixe, mesurer la marge de la corrélation partielle au seuil Fisher-Z, le changement de corrélation et la distance entre les projecteurs des blocs conditionnants \([1,X_S,Z]\). Relever le rang et les normes résiduelles. Une bonne erreur moyenne de reconstruction laisse ouverte la question de la proximité des **espaces sur lesquels Fisher-Z projette**.
3. Réintroduire progressivement l’écart résiduel \(R=Z_B-T(Z_A)\) avec \(Z(\lambda)=T(Z_A)+\lambda R\), pour \(\lambda=0,0{,}25,0{,}5,0{,}75,1\). Comparer à un témoin qui permute les lignes de \(R\) au sein du régime analysé. Cela conserve l’amplitude et la covariance marginale du résidu et rompt son association originale avec les lignes de \(X\). Vérifier que les blocs intermédiaires gardent leur rang. Le point \(\lambda=1\) reconstruit \(Z_B\) par définition. L’information vient des doses **intermédiaires**, du contraste avec le témoin et des décisions qui basculent à conditionnement identique. Ce test localise la sensibilité à l’écart entre encodeurs.

**Livrable décisif.** Une figure montrant par monde où apparaissent les premiers changements, combien de basculements naturels se reproduisent avant l’extrémité, et si cela dépasse le témoin. Ajouter une note reliant le changement de corrélation partielle à la différence de projecteurs et aux normes des résidus. Cette note doit faire une prédiction mesurable sur les basculements.

**GO.** Le résidu observé reproduit plus tôt davantage de basculements que le témoin dans plusieurs strates, ou les marges et la distance de projection discriminent clairement les requêtes qui basculent. Figer la mesure puis la vérifier sur d’autres mondes déjà encodés, en la présentant comme analyse complémentaire. Garder l’unité d’incertitude au niveau du monde.

**NO-GO.** Si le pilote reproduit peu de basculements avant l’extrémité, si l’effet est comparable au témoin, ou si la mesure géométrique explique mal les changements, conserver le résultat de confirmation. Une explication précise du désaccord résiduel reste ouverte.

## 2. Renforcement peu coûteux · Couvrir les objections

| Objection | Expérience ciblée | Quand arrêter |
|---|---|---|
| Le seuil \(R^2=0{,}80\) masque un sous-groupe important | Tracer ensemble couverture et effet pour des seuils fixés de 0,70 à 0,95. Afficher aussi les résultats par type d’alignement et par famille. | Si l’effet reste faible avec une couverture lisible, une figure suffit. Si un sous-groupe se distingue, le définir puis le retester. |
| Le résultat dépend de la procédure PC à 300 lignes | Recalculer Fisher-Z à 1 200 lignes emboîtées. Varier un réglage à la fois sur un sous-ensemble déclaré à l’avance. Garder le contraste principal à 300 lignes. | Si le sens varie, exposer la dépendance au régime. Éviter la grille de réglages exhaustive. |
| La famille triangulaire est trop restrictive | Un seul comparateur inversible plus souple, régularisé, sélectionné sur la calibration. Vérifier qualité bidirectionnelle et conditionnement hors échantillon sur un petit lot. | Élargir seulement si ce comparateur apporte un vrai gain d’alignement hors échantillon. Tester ensuite si ce gain se traduit dans les arêtes. |

**Expérience optionnelle ensuite.** Faire KCI **entre entraînements ordinaires** sur un sous-ensemble apparié, en commençant par 10 variables. Les expériences KCI réalisées répondent à la question sur le cisaillement imposé. Ce nouveau lot est utile si l’analyse Fisher-Z isole un type de désaccord à comparer entre tests. Rapporter ensemble stabilité, rappel et F1 face à la vérité terrain. Le lot KCI exhaustif et les nouveaux entraînements restent de faible priorité tant que ces tests ciblés ne motivent pas un changement d’objectif.

## 3. Piste de méthode, conditionnelle

Si une mesure géométrique simple ou une correction du conditionnement prédit de façon fiable les basculements, essayer d’en faire une **règle de contrôle du pipeline** sur des mondes tenus à part. La comparer à un témoin simple, par exemple la seule proximité au seuil Fisher-Z. Une recommandation vaudrait seulement si elle apporte quelque chose au-delà de cette référence et préserve la justesse du graphe. Un score opérationnel sans vérité terrain élargirait le périmètre vers RQ4 et mérite une coordination avec le groupe. Les interventions sur la fuite restent dans RQ2.

## 4. Manuscrit et décision de soumission

**Commencer maintenant.** La structure de l’article peut déjà suivre quatre résultats. Le contrôle inversible sur encodeur fixe, la réplication sur les latents appris, la séparation entre stabilité et justesse avec KCI, puis la faible contribution des alignements testés dans les désaccords entre entraînements.

**Apport à vérifier.** Les travaux de référence couvrent déjà le PC gaussien, l’erreur qui se propage à l’estimation des corrélations partielles, la forte fidélité et l’identifiabilité iVAE sous hypothèses. Le candidat à la nouveauté est le protocole apparié qui confronte **reparamétrisation contrôlée et variation entre encodeurs**, puis retrace l’écart jusqu’aux requêtes et arêtes. L’audit bibliographique doit chercher des protocoles déjà équivalents. [Kalisch et Bühlmann](https://jmlr.org/papers/v8/kalisch07a.html) · [Harris et Drton](https://jmlr.org/papers/v14/harris13a.html) · [Uhler et al.](https://www.stat.berkeley.edu/~binyu/ps/papers2013/faithfulness13.pdf) · [Khemakhem et al.](https://proceedings.mlr.press/v108/khemakhem20a.html)

**GO pour viser un article autonome.** Le contraste central répété est conservé avec ses limites, l’audit établit une différence précise avec les travaux les plus proches, et l’analyse supplémentaire répond à une objection qui change l’interprétation du résultat. Si le test mécanistique demeure ouvert, une contribution expérimentale peut rester défendable si le protocole comparatif lui-même constitue un apport distinct. Si l’audit retrouve un protocole équivalent et que les nouvelles expériences apportent peu, intégrer le diagnostic comme section du papier Microbio.

```mermaid
flowchart TD
    A["Résultat répliqué et manuscrit en cours"] --> B["Rejouer les tests avant et après ajout du résidu"]
    B --> C{"Le résidu ou la géométrie expliquent les basculements ?"}
    C -->|Oui| D["Confirmer le mécanisme sur d’autres mondes encodés"]
    C -->|Non| E["Borner le diagnostic et tester les objections ciblées"]
    D --> F{"Apport distinct après vérification bibliographique ?"}
    E --> F
    F -->|Oui| G["Viser une soumission autonome"]
    F -->|Non| H["Intégrer le diagnostic au papier Microbio"]
```
