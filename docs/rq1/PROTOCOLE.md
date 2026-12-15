# Protocole de validation RQ1 : bruit structuré et correction de la variance a posteriori

Ce document fixe le plan d'expérience **avant** de lancer l'évaluation. Toute déviation doit être notée dans la section "Journal des déviations" à la fin.

## 1. Question et hypothèses

Question : conditionner PC sur un proxy appris des causes cachées H laisse deux biais, la confusion résiduelle et la fuite. La méthode proposée (iVAE sur données blanchies par un bruit à précision creuse estimé avec une initialisation par u, puis correction de la covariance par la variance a posteriori de l'encodeur) corrige-t-elle ces biais, et fait-elle mieux que les baselines existantes ?

Méthode principale (fixée a priori) : `structure_neuronal_cf_corrige` (blanchiment avec découpage croisé en 2 plis, iVAE neuronal de l'équipe, correction).

Hypothèses :

- **H1** (correction) : sans liens X-X, `ivae_neuronal_corrige` relie moins de paires confondues que `ivae_neuronal`.
- **H2** (bruit structuré) : avec liens X-X (degré 1 et 2), rôle A, la méthode principale a une F1 de squelette plus haute que `ivae_neuronal_corrige`.
- **H3** (baselines) : comparaison à PC, PC avec u, FCI, LRpS+PC, LRpS+GES. **Pas de prédiction directionnelle** : test bilatéral. En particulier, LRpS est attendu comme très compétitif dans le cadre linéaire gaussien.
- **H4** (calibration) : en mécanisme linéaire, rôle A, le taux de rejet à 5 % sur les paires nulles (paires non adjacentes, avec un ensemble séparateur valide) est proche de 5 % pour la méthode principale, y compris sur les paires confondues.
- **H5** (domaine de validité) : au rôle B (u touche H et X), l'avantage de la méthode principale disparaît, et l'écart spectral λ_q / λ_(q+1) est plus faible qu'au rôle A.
- **H6** (test non linéaire) : en mécanisme mlp, avec le test GCM, le vrai H relie moins de paires confondues qu'avec le test de Fisher ; l'écart entre proxy et vrai H observé avec Fisher ne se retrouve pas avec GCM.

## 2. Données

Générateur de l'équipe (`cei_ivae.proxy.make_dataset`) : 30 variables observées, 3 causes cachées, u à 10 environnements.

Grille principale (36 cadres) : (mécanisme, rôle de u) dans {(linear, A), (mlp, A), (linear, B)} x k (enfants par cause) dans {5, 15} x degré moyen du graphe X-X dans {0, 1, 2} x N dans {1 000, 5 000}.

Grille non linéaire (8 cadres) : mécanisme dans {linear, mlp}, rôle A, k dans {5, 15}, degré dans {1, 2}, N = 2 000.

Graines :
- **mise au point** : 0 à 4 (réglage des hyperparamètres uniquement) ;
- **évaluation** : 1000 à 1029 (30 graines), jamais utilisées avant ce protocole.

## 3. Méthodes

Toutes les méthodes à base de PC utilisent le `pc_always` de l'équipe (PC stable, orientation par v-structures et règles de Meek), test de Fisher, alpha = 0,01, |S| <= 3. Nombre de latents : le vrai q = 3 pour toutes les méthodes latentes (choix commun, pas un réglage).

| Nom | Description |
|---|---|
| `oracle_vrai_H` | PC conditionné sur le vrai H (borne haute) |
| `pc_x` | PC sur X seul |
| `pc_u` | PC conditionné sur u (variables indicatrices) |
| `fci_x` | FCI de causal-learn sur X (squelette seulement) |
| `lrps_pc` | LRpS (précision creuse moins faible rang, ADMM) puis PC sur la covariance débarrassée du faible rang |
| `lrps_ges` | idem puis GES (score BIC) |
| `ivae_neuronal` | iVAE de l'équipe (réglages `base`), PC conditionné sur la moyenne a posteriori |
| `ivae_neuronal_corrige` | idem avec correction de la variance a posteriori |
| `structure_lin_cf_corrige` | version linéaire de la méthode (iVAE linéaire exact sur données blanchies) |
| `structure_neuronal_corrige` | méthode sans découpage croisé (même données pour le blanchiment et PC) |
| `structure_neuronal_cf` | méthode principale sans correction |
| `structure_neuronal_cf_corrige` | **méthode principale** |

## 4. Réglage des hyperparamètres (mise au point)

Réglés sur les graines 0 à 4 de la grille principale, avec le critère F1 moyenne du squelette X-X sur les cadres avec liens X-X (degré 1 et 2), puis figés dans `hyperparametres.json` :

- pénalité du graphical lasso du blanchiment, dans {0,005 ; 0,01 ; 0,02 ; 0,05 ; 0,1 ; 0,2}, choisie avec `structure_lin_cf_corrige` (même blanchiment que la méthode principale, sans iVAE neuronal) ;
- (alpha, beta) de LRpS, dans {0,01 ; 0,02 ; 0,05 ; 0,1} x {0,02 ; 0,05 ; 0,1 ; 0,2}.

Les deux familles reçoivent le même budget de réglage, avec accès à la vérité terrain sur les graines de mise au point. Non réglés : alpha de PC (0,01), réglages de l'iVAE (`base`, ceux de l'équipe).

Valeurs retenues (figées le 10 décembre 2026, avant toute évaluation) : glasso = 0,05 ; LRpS alpha = 0,02, beta = 0,05. Les deux optimums sont à l'intérieur de leur grille. Détail des F1 de mise au point dans `hyperparametres.json`.

F1 moyenne de mise au point (degré 1 et 2, version linéaire de notre méthode) : 0,78 pour notre méthode, 0,90 pour LRpS+PC. **LRpS est donc attendu meilleur sur la récupération du graphe dans le cadre linéaire.**

## 5. Mesures

Par monde et par méthode :
- F1, précision, rappel du squelette X-X, SHD (fonctions `graph_scores` de l'équipe) ;
- part des paires confondues reliées, faux liens entre paires non confondues ;
- R²(H | ẑ) pour les méthodes latentes ;
- calibration (mécanisme linéaire seulement) : taux de rejet à 5 % sur les paires nulles. Pour chaque paire non adjacente (i, j), on teste X_a ⫫ X_b | parents observés de a, ẑ, où a est celui des deux qui n'est pas ancêtre de l'autre. Avec le vrai H, cet ensemble sépare la paire (Markov local), donc le taux de rejet attendu est 5 %. Séparé entre paires confondues et autres ;
- écart spectral λ_q / λ_(q+1) de la matrice de contraste entre environnements (diagnostic de l'hypothèse "u ne touche que H").

## 6. Analyse statistique (fixée a priori)

- Par cadre et méthode : moyenne sur les 30 graines et intervalle de confiance à 95 % par bootstrap (2 000 tirages).
- Méthode principale contre chaque baseline : test de Wilcoxon apparié (mêmes mondes) sur la F1, cadre par cadre, cadres avec liens X-X seulement (sans lien X-X, la F1 vaut 0 dès un seul faux lien : on y compare le nombre d'arêtes estimées) ; correction de Holm sur l'ensemble des comparaisons ; seuil 0,05. Verdict "mieux", "moins bien" ou "pas de différence".
- H1, H2, H4, H5, H6 : lus sur les tableaux résumés avec leurs intervalles de confiance.
- Tous les cadres sont rapportés, y compris ceux où la méthode échoue.

Script : `analyse_protocole.py`.

## 7. Limites connues avant de commencer

- Générateur linéaire gaussien par défaut, qui correspond aux hypothèses de la méthode : le rôle B et le mécanisme mlp servent de contrôles hors hypothèses.
- LRpS est notre implémentation ADMM (Ma, Xue, Zou 2013), pas le paquet R de Frot et al.
- Le blanchiment est linéaire : en mécanisme non linéaire, la méthode n'est que partiellement bien spécifiée.
- La correction n'existe que pour le test de Fisher ; dans l'expérience non linéaire, les proxys sont utilisés sans correction.

## 8. Reproduction

Sur Ruche, dans le dossier des scripts :

```
python rq1_protocole.py --mode principal --compter     # 1080
sbatch rq1_protocole_principal.sbatch
sbatch rq1_protocole_nonlineaire.sbatch
python rq1_protocole.py --mode principal --fusionner   # principal.csv
python rq1_protocole.py --mode nonlineaire --fusionner # nonlineaire.csv
python analyse_protocole.py principal.csv
python analyse_protocole.py nonlineaire.csv --nonlineaire
```

Les tâches déjà faites sont sautées : relancer le même sbatch reprend là où il s'est arrêté.

## Journal des déviations

Pendant la mise au point (avant l'évaluation, donc sans effet sur sa validité) :
1. Critère de réglage restreint aux cadres avec liens X-X : sans lien, la F1 est dégénérée.
2. Grille du glasso étendue à 0,1 et 0,2 : l'optimum initial (0,05) était au bord de la grille.
