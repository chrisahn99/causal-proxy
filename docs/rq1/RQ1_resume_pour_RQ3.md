# RQ1 (confusion résiduelle, mécanisme M1) : résumé pour l'axe RQ3

Auteur : Xavier. État au 14 décembre 2026. Tous les résultats viennent de données simulées ; ceux de décembre sont exploratoires (6 à 10 graines), une évaluation pré-enregistrée est en cours.

## 1. Question

RQ1 : à qualité de proxy fixée R²(H | ẑ), le taux d'arêtes parasites entre paires confondues augmente-t-il avec N ? Sous-questions 1.1 à 1.6 de la research direction (effet et loi d'échelle, forme close de ρ_res, qualité de proxy nécessaire, proxys appris contre bruités, confondeur manquant, remèdes).

## 2. Cadre commun à toutes les expériences

- Générateur de l'équipe (`cei_ivae.proxy.make_dataset`) : d = 30 variables observées, q = 3 causes cachées racines H, chacune avec k enfants observés (k = 2, 5 ou 15), graphe X-X Erdős-Rényi de degré moyen 0, 1 ou 2, mécanisme linéaire gaussien par défaut, part de bruit 0,5, standardisation.
- u : 10 environnements, rôle A par défaut (u ne module que la variance de H, facteur dans [0,2 ; 5]).
- PC avec conditionnement systématique sur ẑ (`pc_always`), test de Fisher, α = 0,01, |S| ≤ 3.
- Mesures : part des paires confondues laissées reliées (M1), faux liens entre paires non confondues (M2), rappel des vraies arêtes, R²(H | ẑ) (part de H captée linéairement par le bloc ẑ).

## 3. Résultats du 2 décembre (oracle bruité ẑ = H + η)

Proxy dont la qualité est fixée par construction : erreur indépendante de X, isole M1.

1. **L'effet existe et croît avec N.** R² = 0,95, k = 5 : 2 % de paires confondues reliées à N = 1 000, 13 % à 5 000, 40 % à 20 000. Plus de données rend un proxy imparfait pire.
2. **Forme close.** Cov(X_a, X_b | X_S, ẑ) = c_aᵀ T_S c_b avec T_S = Cov(H | X_S, ẑ) = (V_S⁻¹ + Σ_η⁻¹)⁻¹. Vérifiée à 0,9999 sur 270 paires.
3. **Qualité critique :** 1 - R²(H | ẑ) < z_{α/2} / (s√N), s = rapport signal sur bruit de la cause cachée. Pour s = 1 et N = 20 000, il faut R² > 0,982 ; un MCC de 0,95 ne suffit pas.
4. **Une seule variable** √N · atanh(ρ_res) / z_{α/2} superpose toutes les cases (k, R², N, α).
5. **Proxys appris pires que bruités à R² égal** : iVAE, VAE et ACP créent 30 à 70 fois plus de faux liens entre paires non confondues et perdent 25 à 40 % des vraies arêtes. Un autre mécanisme agit (M2).
6. **Remèdes :** baisser α avec N ou passer à FCI ne corrige pas ; le test de pertinence (|ρ| < δ) coûte du rappel ; corriger la covariance (Cov(ẑ) - Σ_η) retrouve l'oracle (0,6 % contre 41 %, rappel inchangé).

## 4. Résultats du 10 au 12 décembre (proxys appris)

### 4.1 Sous-question 1.6 : correction par la variance a posteriori

- **Théorie (erreur de type Berkson).** Pour une moyenne a posteriori ẑ = E[H | X, u] d'un modèle bien spécifié, l'erreur H - ẑ est non corrélée à toute fonction de (X, u), donc Cov(X, H) = Cov(X, ẑ) et Cov(H) = Cov(ẑ) + E[Cov(H | X, u)]. Il faut **ajouter** la variance a posteriori de l'encodeur (exp(logvar)) au bloc ẑ de la covariance, à l'inverse de l'oracle bruité où l'on retranche Σ_η. Matrice reprojetée sur les SDP avant les tests.
- **iVAE linéaire exact (EM), 108 mondes, 6 graines.** Sans liens X-X : 99 % → 0 % (k = 5), 73 % → 0 % (k = 15), alors que R²(H | ẑ) ≈ 0,84. Avec liens X-X : correction partielle (degré 1, k = 5 : 71 % → 39 %), voire défavorable (degré 2, k = 5 : 52 % → 63 %). La vraie moyenne a posteriori linéaire, corrigée avec sa vraie covariance résiduelle, atteint le niveau du vrai H dans toutes les cases : le principe est exact, c'est le proxy appris qui pèche.
- **iVAE neuronal de l'équipe (Ruche, réglages `base`, 10 graines, 180 mondes).** Sans liens X-X : 86-98 % → 2-6 % (k = 5), 34-86 % → 1-3 % (k = 15). Avec liens X-X : partiel, comme en linéaire. Rappel des vraies arêtes : 53-91 % → 90-100 %.
- **Conditions de validité.** Variance ajoutée × 0,75 : 55 % ; × 1 : 0 % ; × 1,5 : 82 %. La correction exige une variance bien calibrée. Trop de latents (5 pour 3 causes) : correction toujours exacte ; trop peu (2) : échec (33 %).

### 4.2 Le "facteur 4" du 2 décembre

Le taux observé à N correspondait au taux prédit à N/4. Explication : PC teste plusieurs ensembles S par paire et coupe dès qu'un test accepte l'indépendance ; conditionner sur d'autres enfants de H absorbe une partie du résidu. Prédire avec le pire S testé (corrélation résiduelle calculée sur 200 000 lignes du même monde) au lieu de S = ∅ fait passer l'erreur absolue moyenne de 0,22 à 0,10. La prédiction du 2 décembre est une borne haute.

### 4.3 Observations à vérifier (touchent M2, axe RQ2)

- Avec liens X-X, R²(H | ẑ) de l'iVAE linéaire chute de 0,84 à 0,40 (k = 5, degré 2), contre 0,74 pour la vraie moyenne a posteriori.
- Avec `pc_always`, la vraie moyenne a posteriori linéaire (aussi fonction de X) produit peu de faux liens (2 par graphe au degré 2, contre 47 pour l'iVAE linéaire). La seule dépendance de ẑ à X n'expliquerait pas toute l'erreur.
- Hypothèse : le décodeur de l'iVAE suppose les X indépendants sachant z et absorberait les arêtes X-X dans les latents. À confronter au tableau 1 de l'équipe (obtenu avec `pc_nodes`).

## 5. Ce qui concerne directement la RQ3 (invariance)

- **R²(H | ẑ) plutôt que MCC :** cohérent avec nos résultats. La correction marche à R² ≈ 0,84 sans liens X-X ; c'est le contenu du bloc ẑ qui compte, pas l'appariement latent par latent.
- **Même R², graphes différents :** à R² comparable, la vraie moyenne a posteriori linéaire (xproj) et l'iVAE linéaire donnent des graphes très différents dès qu'il y a des liens X-X (2 contre 47 faux liens au degré 2). Si la RQ3 compare des proxys "à R² égal", il faut contrôler la densité du graphe X-X, sinon la fuite peut différer à R² égal.
- **Prédiction (iii), transformations non linéaires et Fisher-z :** en mécanisme non linéaire (`mechanism = mlp`, rôle A, N = 5 000, 6 graines), même le vrai H laisse 20 à 33 % de paires confondues reliées avec Fisher-z, et certains proxys appris font mieux que H (25 % contre 33 %). Hypothèse : avec un test linéaire, ce qu'il faut bloquer est la partie linéaire de la dépendance créée par H, qu'un proxy construit sur la covariance de X capte mieux que H. Cohérent avec une invariance limitée aux transformations affines. À trancher avec un test GCM ou KCI (prévu dans notre protocole, voir 7).
- **Mécanisme `additive` :** tout échoue, vrai H compris (51 % de paires confondues reliées, H linéairement récupérable à 36 %). Ce réglage sort du cadre linéaire-gaussien des tests de Fisher.

## 6. Pistes exploratoires (hypothèses, hors périmètre RQ1)

- **Décodeur qui autorise les liens X-X.** Bruit d'observation à précision creuse (graphical lasso), initialisé par un contraste entre environnements : si u ne module que H, Σ_e (Cov(X | e) - moyenne)² est de rang q et d'image span(W), les liens X-X s'annulent. Appliqué par blanchiment (y = XL, Θ = LLᵀ) avant l'iVAE de l'équipe : 1-13 % de paires confondues reliées avec liens X-X, contre 1-58 % sans. Non validé hors de nos essais.
- **Baseline LRpS** (faible rang plus creux, famille de Frot et al.) : en phase de réglage sur le générateur linéaire, F1 de squelette 0,90 contre 0,78 pour la version linéaire de la piste ci-dessus. Répond au risque cité dans la research direction ("PCA removal + PC may match the iVAE").
- **Diagnostic sur u (RQ4) :** le rapport λ_q / λ_{q+1} de la matrice de contraste vaut environ 21 quand u ne touche que H (rôle A, linéaire), environ 1,2 aux rôles D et E.

## 7. Protocole pré-enregistré (en cours sur Ruche)

- Graines de mise au point 0 à 4 (réglages figés : glasso 0,05 ; LRpS α = 0,02, β = 0,05), graines d'évaluation 1000 à 1029 jamais utilisées.
- Grille : (linear, A), (mlp, A), (linear, B) × k ∈ {5, 15} × degré ∈ {0, 1, 2} × N ∈ {1 000 ; 5 000}, 30 graines, 1 080 mondes.
- Méthodes : oracle vrai H, PC, PC avec u, FCI, LRpS + PC, LRpS + GES, iVAE neuronal avec et sans correction, piste bruit structuré avec et sans découpage croisé ; `pc_always` et métriques de l'équipe (F1, SHD).
- Calibration : taux de rejet à 5 % sur paires nulles (paires non adjacentes, conditionnées sur les parents observés du nœud non ancêtre et ẑ).
- Non linéaire : 240 mondes, test GCM contre Fisher (vrai H, sans proxy, iVAE neuronal, piste bruit structuré).
- Statistiques : intervalles bootstrap 95 %, Wilcoxon appariés, correction de Holm.

## 8. Directions prises et pourquoi

1. **Oracle bruité d'abord** (2 décembre) : isoler M1 avec une qualité de proxy contrôlée, sans fuite.
2. **Correction par la variance a posteriori** : remède cité dans la research direction (1.6), le seul qui retrouvait l'oracle pour les proxys bruités ; il fallait savoir s'il survit aux proxys appris.
3. **iVAE linéaire exact avant le neuronal** : séparer l'effet du modèle de celui de l'optimisation, puis confirmer sur l'iVAE réel de l'équipe.
4. **Explication du facteur 4** : point resté ouvert dans le rapport du 2 décembre.
5. **Protocole pré-enregistré** : les résultats de décembre ont été obtenus en réglant au vu des résultats, avec notre propre PC et peu de graines ; il faut des graines neuves, des baselines et des statistiques appariées avant toute affirmation.

## 9. Encore ouvert dans la RQ1

- Lien entre la qualité critique et le "0,999 nécessaire" de l'étude microbiote (1.3).
- Test adapté aux proxys de Liu et al. 2024 (1.6).
- Résultats du protocole.
