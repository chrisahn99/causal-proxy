# RQ3 · Même information latente, même graphe ?

**Microbio · Paul Chevalier · 5 décembre 2026 · Protocole de travail v1**

> **Décision.** Fixer le modèle, les observations et le graphe. Changer uniquement les coordonnées du bloc latent. Mesurer quelles décisions de PC changent, pourquoi elles changent et si un test mieux adapté préserve les vraies arêtes. Aucun nouvel essai n’a été lancé pour cette note.

**Pour commencer aujourd’hui** — Lis les sections 1 et 2, refais la preuve du §2.3 à la main, puis examine le script `rq3_pilote.py` sans le lancer. Si tu as deux heures, consacre les 40 dernières minutes au §3. Le plan de lecture M2 et la répartition du travail sont aux §§7–8.

## 1. Contrat scientifique

**Question pour le papier.** *Which reparameterizations of a latent conditioning block preserve the decisions of constraint-based causal discovery, and at what cost in statistical power?*

On évalue les adjacences directes entre les variables observées $X$ du DAG générateur, sans orientation. $H$ désigne les causes cachées simulées, $U$ le contexte auxiliaire et $Z$ le bloc fourni à PC. À chaque test de la paire $(i,j)$, on conditionne sur **tout** $Z$ et sur les variables $X_S$ choisies par PC. Dans le rapport du projet, cette procédure s’appelle **pc_always**. La procédure **pc_nodes** choisit des coordonnées de $Z$ comme nœuds séparateurs et répond à une question différente.

| Responsable | Ce qu’on lui laisse | Frontière de RQ3 |
|---|---|---|
| RQ1 | Courbe des fausses arêtes en fonction de la taille à qualité de proxy fixée, correction de la confusion résiduelle | Notre contraste est toujours apparié entre $Z$ et $T(Z)$ pour un même nombre de lignes. |
| RQ2 | Réutilisation des variables testées, encodeurs par paire et corrections | Aucun score de fuite, aucune suppression de variables. Le résultat principal se démontre déjà avec $Z=T(H)$. |
| RQ3 | Équivalence des représentations pour les tests et le squelette | Distinguer information, projection linéaire et décision statistique. |
| RQ4 | Prédiction du gain de F1 sans vérité terrain et transfert à Lusis | Le désaccord sous transformation sert à éprouver une procédure. Sa capacité à prédire la véracité d’une arête n’est pas établie. |

**Décision à valider en équipe.** « Confirme-t-on le squelette direct X–X et le conditionnement systématique sur le bloc, avec la possibilité de réfuter C3 à $R^2$ apparié ? Peut-on réserver les graphes à hubs et modulaires à notre validation finale ? »

### Comment relier l’ancienne RQ3 à la nouvelle

Avant, on comparait deux entraînements et on demandait si des scores de récupération proches impliquaient des graphes proches. Maintenant, on commence par une situation où l’équivalence d’information est certaine. On sait alors attribuer un désaccord à la façon dont la procédure exploite les coordonnées. E5 et E6 ramènent ensuite la question aux réseaux.

**Premier contrôle positif à présenter.** Prendre les mêmes lignes de deux facteurs indépendants standards et tourner les axes de 45 degrés. Le meilleur appariement par corrélation absolue passe en population de 1 à $1/\sqrt{2}$, tandis que le bloc reconstruit chaque facteur par régression linéaire avec $R^2=1$. Avec Fisher et le bloc complet, le graphe doit rester identique jusque sur l’échantillon observé. Comparer ensuite avec le §2.4, où deux blocs de même qualité produisent des corrélations partielles différentes. Montrer les deux cas ensemble explique ce que signifie « latents différents ».

### Éléments déjà disponibles

- **Grille du 3 décembre.** À 30 X, F1 moyen de 0,44 pour PCA, 0,50 pour VAE, 0,51 pour iVAE, 0,76 pour X seuls et 0,93 pour H. Dix mondes et cent initialisations par réseau et monde. À $R^2$ proches par facteur, les médianes de désaccord sont de 10 à 11 arêtes, y compris au sein d’une même famille. Les paires réutilisent les entraînements.
- **Campagne du 4 décembre.** Sur cinq X principaux, la dégradation de 75 à 2 400 lignes touche 15 des 20 configurations iVAE retestées et le VAE suit une tendance similaire. Les configurations ont été choisies après exploration. Cette observation motive RQ1 et ne démontre aucun mécanisme de RQ3.
- **Trois contrôles cubiques existants.** À $n=150$ et $\alpha=0{,}01$, passer de $H$ à $H^3$ change 3 décisions Fisher sur 3 et 2 décisions KCI sur 3. Les trois comparaisons concernent un test local. Elles ne donnent ni un taux calibré ni un résultat de graphe.
- **Conséquence.** Transformer une sortie d’encodeur fixée isole un effet de coordonnées. Comparer deux réseaux réentraînés mélange plusieurs effets. Même une forte sensibilité artificielle de $Z$ ne prouvera pas qu’elle explique le F1 historique de 0,51.

**Sources internes** — Rapport du 26 novembre, *When does conditioning on learned confounder proxies help structure learning?*, §§1.4, 2.4, 4 et 5.1–5.4, pages 5, 8–9, 11 et 13–16. CR6 du 26 novembre et CR8 du 2 décembre. [Grille et contrôles du 3 décembre](https://chatgpt.com/library?file_id=libfile_c3b8180868c88191888b5adc180c3a49&account_id=personal), fichiers probe/task_00 à task_02. [Désaccords à R² proches](https://chatgpt.com/library?file_id=libfile_2d9a747126f48191ae117ddc9e136b00&account_id=personal). [Campagne du 4 décembre](https://chatgpt.com/library?file_id=libfile_0e13e25b126c8191b9e8f924d4bc682c&account_id=personal), BILAN.md et README.md.

## 2. Début de la note théorique

### 2.1. Le conditionnement exact dépend de l’information

Soit $T$ une bijection mesurable d’inverse mesurable sur le support pertinent. Comme $T(Z)$ est fonction de $Z$ et réciproquement, les tribus $\sigma(X_S,Z)$ et $\sigma(X_S,T(Z))$ coïncident à des ensembles négligeables près. L’indépendance conditionnelle s’écrit, pour toutes fonctions bornées mesurables $f,g$ et $\mathcal F=\sigma(X_S,Z)$,

$$
\mathbb E[f(X_i)g(X_j)\mid\mathcal F]
=\mathbb E[f(X_i)\mid\mathcal F]\mathbb E[g(X_j)\mid\mathcal F].
$$

Changer de coordonnées laisse donc chaque réponse d’un oracle d’indépendance inchangée. Par récurrence sur les étapes d’un PC déterministe, mêmes réponses et mêmes voisinages donnent le même squelette. Ce résultat compare deux sorties. Il ne garantit pas que le squelette est vrai, notamment si le proxy est incomplet, si la fidélité échoue ou si la profondeur est tronquée.

### 2.2. Le test de corrélation partielle dépend d’un espace linéaire

Pour une requête fixée, poser $C=[\mathbf 1,X_S,Z]$, $P_C=CC^+$ et $M_C=I-P_C$. La corrélation partielle empirique est le cosinus de l’angle entre $M_CX_i$ et $M_CX_j$, si les deux résidus sont non nuls.

Si $Z'=ZA+\mathbf 1b^\top$ avec $A$ inversible, alors $\mathrm{col}(C')=\mathrm{col}(C)$. Les projecteurs et les résidus coïncident. Pour le même rang et le même calcul des degrés de liberté, Fisher-Z donne la même statistique sur chaque échantillon. C’est une propriété algébrique, indépendante de la normalité. La validité de la p-value requiert des hypothèses supplémentaires.

En pratique, vérifier le rang, la stabilité numérique, la présence d’une constante et l’absence de régularisation dépendant des coordonnées. Une pénalité ridge standard n’est pas invariante à tout changement d’échelle. Avec $m$ colonnes de conditionnement indépendantes hors constante, la statistique usuelle est $\sqrt{n-m-3}\operatorname{atanh}(r)$. Ne pas oublier les dimensions de $Z$.

### 2.3. Un exemple à savoir refaire devant les PI

Soient $H,\varepsilon_1,\varepsilon_2$ indépendants, gaussiens centrés réduits, $X_1=H+\varepsilon_1$, $X_2=H+\varepsilon_2$. La paire est indépendante conditionnellement à $H$ et à $H^3$. Mais la projection linéaire de $H$ sur $H^3$ vaut $H^3/5$, puisque $\mathbb E H^4=3$ et $\mathbb E H^6=15$. Ainsi

$$
\operatorname{Var}(H-H^3/5)=1-9/15=0{,}4,\qquad
\rho^{\rm lin}_{12\cdot H^3}=\frac{0{,}4}{1+0{,}4}=\frac27.
$$

Les deux régressions laissent la même composante non linéaire dans leurs résidus. Le vrai conditionnement l’élimine. **Fisher peut ainsi rejeter de plus en plus souvent une indépendance conditionnelle vraie** car la corrélation partielle de population qu’il vise est non nulle. Cette erreur de spécification persiste avec une infinité de données.

**Extension utile pour ne pas dépendre du cube.** Pour $g_\lambda(h)=h+\lambda h^3$, $\lambda\ge0$, la pente est partout positive et l’inverse est régulier. L’erreur de projection vaut

$$
v_\lambda=1-\frac{(1+3\lambda)^2}{1+6\lambda+15\lambda^2}
=\frac{6\lambda^2}{1+6\lambda+15\lambda^2}.
$$

La corrélation partielle vaut $v_\lambda/(1+v_\lambda)$. À faible $\lambda$, l’effet est d’ordre $\lambda^2$. Un pilote de petite taille peut donc manquer un effet réel. Confronter les moments empiriques à cette courbe avant d’interpréter les rejets.

### 2.4. Même information et mêmes R² par facteur

Prendre $H_1,H_2$ indépendants, standards gaussiens. Poser $A=(H_1+H_2)/\sqrt 2$ et $B=(H_1-H_2)/\sqrt 2$. Alors $A,B$ sont indépendants standards. Définir

$$
Z_a=(g(A),B),\qquad Z_b=(A,g(B)),\qquad
X_1=A+\varepsilon_1,\quad X_2=A+B+\varepsilon_2.
$$

Avec $g$ croissante inversible, de variance finie et $v$ l’erreur quadratique de projection avec constante d’une normale standard sur son image, chaque $H_j$ a le même $R^2_{\rm lin}=1-v/2$ dans les deux blocs. En effet, la composante mal projetée pèse $1/\sqrt2$ dans chacun des $H_j$. Les deux blocs préservent toute l’information.

| Bloc | Résidus linéaires de $X_1,X_2$ | Covariance | Corrélation |
|---|---|---:|---:|
| $Z_a$ | $r_A+\varepsilon_1,\ r_A+\varepsilon_2$ | $v$ | $v/(1+v)$ |
| $Z_b$ | $\varepsilon_1,\ r_B+\varepsilon_2$ | 0 | 0 |

Ici $r_A$ et $r_B$ sont les résidus de projection de $A$ et $B$ sur leur image. Avec le cube, les deux $R^2$ valent 0,8 et les corrélations valent $2/7$ et 0. Avec deux X seulement, la décision du test est déjà la décision du squelette. Ajouter ensuite $X_3=0{,}6X_1+\varepsilon_3$ pour vérifier qu’une vraie arête reste détectable.

**Portée.** La proposition réfute une garantie universelle fondée sur les seuls $R^2$ par facteur pour PC avec Fisher. Elle ne réfute pas l’égalité des indépendances conditionnelles ni une tendance moyenne propre à une famille de réseaux. Le passage de $H$ à $(A,B)$ est une rotation. Ne pas l’attribuer automatiquement à l’ambiguïté autorisée par un théorème iVAE particulier.


## 3. Proposition à faire relire pour le papier

### 3.1. Une limite de l’invariance exacte sur échantillon fini

**Statut.** Démonstration de travail complète ci-dessous. Originalité bibliographique et intérêt pour IJCAI à vérifier séparément avec l’encadrement.

**Énoncé.** Fixons les observations de toutes les variables hors bloc, les réglages du test et, pour une procédure aléatoire, sa graine. Soit $F(Z)$ une statistique définie sur toutes les matrices à $n$ lignes distinctes de $\mathbb R^k$, $k\ge2$. Supposons que pour tout échantillon elle est inchangée sous chaque transformation affine inversible des lignes et sous chaque bijection strictement croissante appliquée à une coordonnée, les autres restant fixes. Alors $F$ est constante en $Z$ sur ce domaine.

**Preuve constructive.**

1. **Séparer les premières coordonnées.** Pour des lignes distinctes $z_i$, choisir $a$ tel que $a^\top(z_i-z_j)\ne0$ pour toute paire. On évite une union finie d’hyperplans. Compléter $a$ en base pour obtenir une application linéaire inversible dont la première coordonnée $t_i$ est distincte sur les $n$ lignes.
2. **Écrire une colonne arbitraire en gardant la colonne source.** Soit $y_i$ une autre coordonnée et $b_i$ la valeur souhaitée. Interpoler par une fonction affine par morceaux $f(t_i)=b_i-y_i$, prolongée constamment aux extrémités. Choisir $L>0$ assez grand pour que $g(t)=f(t)+Lt$ soit strictement croissante sur toute la droite. C’est une bijection de $\mathbb R$. Appliquer successivement $t\gets g(t)$, $y\gets y+t$, $t\gets g^{-1}(t)$, $y\gets y-Lt$. Ces quatre opérations autorisées réalisent $y_i\gets b_i$ en restaurant $t_i$.
3. **Ramener le nuage à une forme commune.** Par l’étape 2, écrire l’indice $i$ dans la deuxième coordonnée. Prendre cette deuxième coordonnée comme source pour annuler chacune des $k-1$ autres colonnes. Les lignes deviennent $(0,i,0,\ldots,0)$. À chaque étape intermédiaire les lignes restent distinctes.
4. **Conclure.** Tout nuage ordonné de lignes distinctes se ramène à cette forme commune. L’invariance à chaque opération implique l’égalité des valeurs sur tous ces nuages. L’interpolation dépend des points, ce qui est autorisé car l’invariance demandée est universelle et point par point. $\square$

**Corollaire statistique.** Considérer deux modèles gaussiens avec $k=2$ et des variables de base normales standard indépendantes. Sous le nul, $Z=(H,B)$, $X=H+e_1$, $Y=H+e_2$. Sous l’alternative, $Z$ a la même loi et est indépendant de $(X,Y)$, $X=\sqrt2 e_1$ et $Y=X/2+\sqrt{3/2}\,e_2$. Les deux lois marginales de $(X,Y)$ sont gaussiennes de variances 2 et covariance 1. Pourtant $X\perp Y\mid Z$ uniquement sous le nul. Une décision satisfaisant l’énoncé a donc exactement la même probabilité de rejet dans les deux modèles. Si elle est de niveau $\alpha$ pour ce nul, sa puissance contre cette alternative est au plus $\alpha$.

**Piste quantitative.** Pour une statistique réelle dont chaque opération élémentaire change la valeur d’au plus $\epsilon$ uniformément, la construction coûte au plus $1+4k$ opérations par nuage. L’oscillation entre deux nuages est donc au plus $(2+8k)\epsilon$. Appliquer ce raisonnement à une probabilité de rejet conditionnelle donne une borne de puissance sur l’exemple précédent. La borne peut être vide et ne s’étend pas d’office aux transformations de distorsion bornée. Vérifier avec le PI si cette extension mérite une proposition séparée.

**Limites à conserver dans le texte du papier.**

- En dimension 1, les rangs fournissent un contre-exemple à la conclusion générale. Les deux coordonnées de la preuve sont essentielles.
- La preuve exploite des transformations potentiellement très déformantes et la fermeture par composition. Elle ne concerne pas directement une famille paramétrique bornée, l’invariance moyenne ou asymptotique, ni un test seulement défini pour des matrices de plein rang.
- Elle interdit l’exploitation de $Z$ sous les hypothèses indiquées. La statistique peut toujours dépendre de $X,Y,X_S$. L’argument de puissance requiert les deux lois explicites ci-dessus.
- Une application qui exige uniquement l’invariance aux transformations monotones d’axes identifiés peut utiliser des rangs. Une procédure affine peut utiliser les projections. Les deux exigences simultanées sont particulièrement fortes.
- **Contre-lecture prioritaire.** Comparer à [Michor et Vizman](https://arxiv.org/abs/dg-ga/9406005) sur la transitivité, à [Kornblith et al.](https://proceedings.mlr.press/v97/kornblith19a.html) sur l’invariance des représentations et à [Shah et Peters](https://arxiv.org/abs/1804.07203) sur les limites des tests CI. Leurs hypothèses et conclusions diffèrent. L’antériorité exacte du groupe engendré reste ouverte dans notre revue.

## 4. Pilote reproductible et décisions

### Point de départ préparé

Le fichier compagnon **rq3_pilote.py** contient les contrôles de projection et de rang, le contre-exemple à deux facteurs, des alternatives avec une vraie arête et la production de CSV appariés. Il teste **une paire**. Il n’entraîne aucun réseau et n’implémente pas PC complet. Sa syntaxe a été vérifiée, ses calculs restent à exécuter.

Pour un lancement ultérieur dans un environnement Python 3.10+ avec NumPy et SciPy, placer le script dans le répertoire courant. La première commande exécute seulement les contrôles numériques. La seconde constitue le pilote. Chacune utilise des données synthétiques locales, sans contact avec Ruche.

~~~bash
python rq3_pilote.py --check
python rq3_pilote.py --run --reps 500 --seed 20261204 --out pilote_v1
~~~

Ouvrir d’abord **summary.csv**. Chaque ligne regroupe une taille, un coefficient direct, un type de test et une transformation. Lire **reject_rate** comme une fréquence de rejet de l’indépendance, puis **flip_rate** comme la fraction de décisions différentes de celles du bloc de référence avec le même test. **paired_ab.csv** compare directement les deux blocs de même $R^2$. **trials.csv** donne la trace par répétition. L’option de lancement refuse un dossier déjà présent.

### Étape 1 · Vérifier les contrôles avant les réseaux

| Essai et hypothèse | Manipulation et invariants | Contrôles et mesures | Résultat attendu et décision en cas d’échec |
|---|---|---|---|
| **E0.** Les moments du §2 décrivent la projection. | Même $A,B,e_1,e_2$ pour toutes les variantes. Cube et $g_\lambda$ avec $\lambda=0{,}1$ et $0{,}5$. | Identité, inversion exacte. Comparer $R^2$ et $r$ moyens aux formules, puis examiner leur évolution avec $n$. | Les moyennes se rapprochent des cibles à grand $n$. Sinon vérifier d’abord les moments, le centrage et les indices. |
| **E1.** L’invariance prévue est exacte. | Changer la base du bloc complet, garder données, $S$, seuil et méthode de projection. | Rotation, translation, échelle, permutation, rangs monotones, matrice singulière. Comparer statistiques puis décisions. | À précision numérique près, aucune divergence affine avec Fisher. Aucune divergence monotone pour les rangs sans ex æquo. Stop si un contrôle échoue. |
| **E2.** Une transformation inversible peut produire une décision différente. | $X_1=A+e_1$, $X_2=A+B+\beta X_1+e_2$. $\beta=0,0{,}15,0{,}4$. $n=150,300,1000$. 500 tirages indépendants par taille, appariés entre variantes. | Fisher brut et scores normaux de rang sur Z. Ajouter ensuite GCM et KCI sur 30–50 tirages pour chronométrage seulement. | Contraste cubique sur A contre B sous le nul. Vérifier le coût en puissance sous $\beta\ne0$. Si seuls les cubes extrêmes ont un effet, limiter le passage à l’échelle. |
| **E3.** Les divergences locales changent le graphe. | PC-stable, 10 X, 2 H, 300 lignes, 20 tirages pour chacune des quatre structures chaîne, fourche, collisionneur, causes communes multiples. Même échantillon et ordre par comparaison. | H, rotation, déformation d’un axe, mélange inversible et inverse. Distance de Jaccard, FP, FN, premier test divergent. | Si seules les p-values changent et que les squelettes restent identiques, ne pas lancer la grille neuronale complète. |

**Décision après E2.** À $n=300$, $\alpha=0{,}01$, $\beta=0$, tester d’abord le contraste $Z_a$ contre $Z_b$ avec $\lambda=0{,}5$. Retenir comme seuil exploratoire un écart apparié de rejet de 10 points, intervalle à 95 % excluant zéro, avec les contrôles E1 satisfaits. Réserver $\lambda=0{,}1$ et les autres tailles à l’étude de sensibilité. Pour GCM et KCI, un premier lot de 30 à 50 sert uniquement à juger le coût et les anomalies. À 1 %, même 500 essais n’impliquent que cinq rejets attendus sous un test bien calibré. Prévoir 5 000 à 10 000 répétitions rapides sous le nul pour une affirmation précise de calibration. Utiliser Wilson pour un taux et rééchantillonner les paires entières pour une différence.

**Point de vigilance.** Sous une transformation croissante, les scores normaux de rang sur $Z$ sont identiques par construction. Cette vérification est un contrôle du code. Pour attribuer une utilité à la méthode, il faut mesurer la calibration, la puissance et la conservation des adjacences vraies. Les scores normaux de rang sur Z seuls ne sont pas l’algorithme Rank PC complet de Harris et Drton.


## 5. Validation appariée sur les graphes

**Données.** Démarrer dans un environnement de reconstruction fixé. $U$ module $H$, sans effet direct sur $X$ pour l’expérience principale. Par exemple, des $H_j$ indépendants conditionnellement à $U$ avec moyennes et variances dépendantes de l’environnement, puis $X=BX+LH+\varepsilon$ avec $B$ triangulaire stricte et innovations indépendantes. Le squelette de $B$ donne la vérité. Conserver la loi de $H$ standard dans l’environnement du contre-exemple. Pour les mécanismes non linéaires, H avec Fisher constitue une référence de procédure et ne donne pas nécessairement le meilleur score.

| Partition | Lignes initiales | Usage autorisé |
|---|---:|---|
| Entraînement | 1 700 | Standardisation, PCA, VAE, iVAE |
| Validation | 300 | Arrêt anticipé et réglages des modèles |
| Calibration | 500 | Ajustement des sondes H–Z, appariement par validation croisée interne, choix des signes et permutations |
| Reconstruction | 300 puis 1 200 | Tests et métriques finales uniquement |

Sur la calibration, ajuster $H\simeq \mathbf1 b^\top+ZW$ par moindres carrés. Pour sélectionner les paires de modèles, utiliser les prédictions hors pli sur la calibration. Réajuster ensuite sur toute la calibration et figer $b,W$ avant d’évaluer les $R^2$ par facteur sur les observations inédites. Pour le MCC, choisir l’affectation hongroise des corrélations absolues et les signes sur la calibration. Ne pas les optimiser de nouveau sur le test. Pour une méthode de rang intégrée au test, les rangs de l’échantillon testé font partie de la statistique. Aucun $H$ de test ne sert au choix d’une transformation.

**Métrique principale au niveau du graphe.** Si $E$ et $E'$ sont les squelettes estimés avec $Z$ et $T(Z)$,

$$
D_J(E,E')=\frac{|E\triangle E'|}{|E\cup E'|}.
$$

Fixer $D_J=0$ si les deux sont vides et publier leur fréquence. Rapporter aussi F1, précision, rappel, FP, FN, taille du graphe et SHD non orientée. Un graphe vide constant obtiendrait une invariance parfaite.

**Protocole commun.** PC-stable, bloc entier, $\alpha=0{,}01$, profondeur maximale de trois X en plus du bloc. Pour les petits graphes, comparer à la profondeur complète et vérifier que les séparateurs nécessaires sont accessibles. Journaliser $(i,j,S)$, statistique, p-value, rang, conditionnement numérique, décision et motif de suppression. Rejouer l’union des requêtes des deux parcours avec les mêmes $S$ afin de séparer la première divergence directe de ses conséquences sur les voisinages.

| Expérience | Hypothèse et manipulation | Ce qui reste fixe et contrôles | Mesures, résultat attendu et décision |
|---|---|---|---|
| **E4 · Interaction test × représentation** | Croiser X seuls, H, H transformé, PCA, VAE et iVAE avec Fisher, scores normaux sur Z, Rank PC de référence et GCM. KCI sur petits mondes. | Sauver chaque Z une fois. Mêmes données, dimension $k=q=3$, budget réseau et graines appariées. Oracle bruité indépendant facultatif. X seuls ne subit aucune transformation de Z. | Comparer les variations de $D_J$ entre tests sur les mêmes mondes et vérifier le rappel. Si le classement change sans gain de justesse, décrire une sensibilité et éviter toute recommandation de correction. |
| **E5 · Suffisance du R²** | Comparer d’abord les deux blocs du §2.4 puis des paires apprises de même monde, avec écarts maximaux de 0,02 puis 0,05 par facteur. | Même test, $n$, $k$ et données. Rotations et inverses comme contrôles. Aucun appariement sur les graphes finaux. | $D_J$, nombre d’arêtes différentes et couverture de l’appariement. Si le recouvrement des distributions est faible, ne pas extrapoler aux familles non appariées. |
| **E6 · Pertinence pour les réseaux** | Pour chaque Z brut, appliquer une rotation puis séparément une déformation monotone et un cisaillement $(z_1,z_2+\lambda z_1^2)$, à amplitude prédéfinie. Comparer aussi le Z natif avec sa version normalisée par rang. | Même encodeur et données. Contrôles d’inversion. En simulation uniquement, apprendre sur calibration une régression souple vers H pour apprécier la récupération accessible. | Examiner séparément la sensibilité provoquée et le gain réel sur Z natif. Si seules les transformations artificielles créent l’effet, retirer l’explication des mauvais scores historiques. |
| **E7 · Généralisation** | Geler code, paramètres et contraste avant de révéler les graphes à hubs et modulaires. | Développer sur DAG à niveaux et Erdős–Rényi. Réserver aussi un autre mécanisme d’observation. Même grille réduite pour tous les tests finalistes. | Publier les résultats par famille et intervalles appariés. Si l’effet s’inverse, préciser le domaine d’application. Aucune nouvelle sélection sur E7. |

**Répétitions et décision.** En validation, 20 graphes indépendants par famille, 3 jeux de données par graphe, 3 graines par réseau. En confirmation, viser 30 graphes inédits par famille puis ajuster l’effectif avant ouverture selon la variance entre graphes du pilote. Moyenner d’abord les répétitions imbriquées. Bootstrap apparié des graphes dans chaque famille, puis éventuellement des données et des graines à l’intérieur de chaque graphe. Ne jamais traiter les arêtes, les paires de modèles ou les initialisations comme autant de graphes indépendants.

**Critère de recommandation de méthode.** Viser une réduction relative d’au moins 30 % de $D_J$ quand la référence est non nulle, avec perte de rappel inférieure à 5 points, sans dégradation importante de calibration. Préspécifier aussi les écarts absolus. Ce seuil pratique est une proposition de travail. Une absence de gain ne réfute pas le contre-exemple.

## 6. Passage à l’échelle

Lancer seulement après E3 et un premier E6 réduit à cinq mondes. Point central $d=30$, $q=k=3$, $N_{\rm train}=1700$, $N_{\rm PC}=300$. Une seule variation à la fois. Vingt graphes par taille en première passe, trois graines réseau lorsque l’entraînement change. Réutiliser le point central.

| Ordre | Axe | Contrôle et objectif | Arrêt |
|---|---|---|---|
| S1 | $N_{\rm PC}=150,300,1200,2400,5000$ | Même encodeur, lignes emboîtées, contraste apparié par transformation. Distinguer différence de population et bruit d’estimation. | Si seules les erreurs brutes varient, transmettre à RQ1 et arrêter cet axe. |
| S2 | $d=10,30,60,100$ | Degré moyen et nombre d’enfants de H documentés, mêmes tailles de données. Suivre $D_J$, rappel et nombre de requêtes. | Arrêter à 60 si le coût par graphe ou la troncature des séparateurs empêche une interprétation. |
| S3 | $N_{\rm train}=425,1700,6800,20000$ | Même jeu de reconstruction. Comparer entraînement à convergence et, en contrôle, à mises à jour égales. | Si le contraste est stable aux premières tailles, réserver 20 000 à l’annexe. |
| S4 · facultatif | $k=q=1,2,3,5,10$ | $d=60$. Vérifier la différence conceptuelle entre 1 et plusieurs dimensions. | Ne pas interpréter une hausse du coût de conditionnement comme une preuve du §3. |

**Budget.** Aucun chronométrage nouveau. Le rapport interne §6.4 mentionne environ 16 min pour 320 tâches hétérogènes sur huit workers Apple et 60–90 s pour certains travaux GCM à 30 X. Les premières lignes de la campagne du 4 décembre indiquent environ 3 s par petit réseau. Ces mesures ne décrivent pas le temps du nouveau protocole sur Ruche.

1. Chronométrer sur CPU puis sur un petit lot Ruche cinq mondes par taille et test. Mesurer séparément entraînement, transformation, PC, nombre de requêtes, mémoire maximale et écriture.
2. Pour chaque bloc $c$, multiplier les tâches restantes par le temps moyen mesuré et sommer les blocs. Donner aussi un scénario prudent avec le 90e percentile. Compter chaque entraînement une seule fois.
3. Pour $W$ workers réellement disponibles et un rendement $\eta$ estimé sur le lot témoin, temps mural approximatif $T_{\rm CPU}/(W\eta)$ hors attente. À titre d’exemple seulement, 100 h CPU à 32 workers et 75 % de rendement donnent 4 h 10.
4. Une tâche par monde et graine de données, un thread par worker. Conserver les sorties Z, les configurations, les graines et les temps. Ne pas généraliser KCI aux grandes tailles avant mesure. Si le budget dépasse 100 h CPU, revoir le plan avant le lot suivant. Cette limite proposée peut être modifiée.

**Indispensable au papier** — preuves des §§2.1–2.4, audit de nouveauté du §3, contrôles de puissance, E3 à E7, au moins deux tailles de reconstruction et deux dimensions de graphe. **Facultatif** — KCI à grande échelle, 100 X, 20 000 lignes, S4 complet, FCI/GES, optimisation de U et transfert sur données privées.

## 7. Parcours M2 ciblé

Ton acquis en modèles graphiques et en régression suffit pour commencer. La notion à travailler en premier est la différence entre projeter dans l’espace des fonctions mesurables d’une variable et projeter sur ses seules coordonnées linéaires.

| Priorité et durée indicative | Ressource | Question à résoudre sans regarder la note |
|---|---|---|
| **1 · 60 min** | [MIT 18.175, lecture 25, espérance conditionnelle](https://ocw.mit.edu/courses/18-175-theory-of-probability-spring-2014/f33e55917467aa3cf5afa57ec32f4a6a_MIT18_175S14_Lecture25.pdf) | Pourquoi $\sigma(H)=\sigma(H^3)$ alors que les espaces linéaires engendrés diffèrent ? Écrire $\mathbb E[H\mid H^3]$ puis sa meilleure prédiction linéaire. |
| **2 · 60 min** | [MIT 14.382, cours 1, moindres carrés et résidualisation](https://ocw.mit.edu/courses/14-382-econometrics-spring-2017/c62d33e015c910b0d126bcc9344cf2c5_MIT14_382S17_lec1.pdf) | Démontrer le §2.2 avec Frisch–Waugh–Lovell et retrouver le complément de Schur. Qu’est-ce qui change avec une pénalité ridge ? |
| **3 · 90 min** | [Peters, notes de causalité, chap. 4](https://people.math.ethz.ch/~jopeters/jonas_files/scriptChapter1-4.pdf) et [Colombo & Maathuis, PC-stable](https://jmlr.org/papers/volume15/colombo14a/colombo14a.pdf) | Dessiner chaîne, fourche et collisionneur. Exécuter PC à la main. À quelle étape une seule erreur modifie-t-elle les futurs séparateurs ? |
| **4 · 90 min** | [Harris & Drton, Rank PC](https://jmlr.csail.mit.edu/papers/volume14/harris13a/harris13a.pdf), modèle non paranormal et estimateurs de rang | Pourquoi les rangs sont-ils invariants à une transformation croissante ? Pourquoi cela ne suffit-il pas après un mélange non linéaire des axes ? |
| **5 · 90 min** | [Khemakhem et al., iVAE, §§3–4](https://proceedings.mlr.press/v108/khemakhem20a/khemakhem20a.pdf) et [Joshi et al., UAI 2026](https://proceedings.mlr.press/v337/joshi26a.html) | Quelle équivalence garantit chaque théorème ? Distinguer statistiques suffisantes, axes, moyenne a posteriori et récupération individuelle de H. |
| **6 · 90 min** | [Shah & Peters, GCM](https://arxiv.org/abs/1804.07203) et [Zhang et al., KCI](https://proceedings.mlr.press/r9/zhang11b.html) | Pourquoi un produit de résidus peut-il manquer une alternative ? Quels choix de régression, noyau et régularisation peuvent modifier la puissance ? |
| **7 · approfondissement** | [Michor & Vizman](https://arxiv.org/abs/dg-ga/9406005), [Kornblith et al.](https://proceedings.mlr.press/v97/kornblith19a.html), [Beyond Normal](https://papers.nips.cc/paper/2023/file/36b80eae70ff629d667f210e13497edf-Paper-Conference.pdf) | Comparer les groupes de transformations, les domaines et les quantificateurs avec le §3. Écrire trois lignes sur la différence réelle avec chaque article. |

### Quatre questions pour ton prochain point PI

1. **Pourquoi U peut-il aider ?** Les variations des lois de $H_j\mid U$ restreignent les représentations compatibles avec les distributions observées. Vérifier la factorisation conditionnelle, l’injectivité du mélange et la condition de rang sur la variation des paramètres naturels. Pour $q$ facteurs et $s$ statistiques par facteur, le théorème de base utilise $qs+1$ valeurs de contexte avec $qs$ différences indépendantes. Compter les environnements ne suffit pas.
2. **L’ELBO assure-t-elle $Z=H$ ?** Non. Distinguer identification du modèle en population, estimation avec approximation variationnelle et erreur de prédiction individuelle en présence de bruit. Des liens entre X peuvent induire un bruit corrélé conditionnellement à H. Vérifier son adéquation au décodeur avant d’invoquer un théorème.
3. **Pourquoi peut-on obtenir $R^2=0{,}8$ avec une information parfaite ?** Le $R^2$ utilisé mesure la capacité de prédiction linéaire. La racine cubique récupère exactement l’entrée, alors qu’une droite laisse un résidu.
4. **Pourquoi une meilleure invariance ne garantit-elle pas un meilleur graphe ?** Un algorithme qui renvoie toujours le même graphe est invariant. Il faut simultanément tester sa capacité à séparer les deux modèles du §3 et à conserver les vraies arêtes.

## 8. Répartition du travail pour le 10 décembre

| Quand | Paul | Travail préparé ou automatisable | Livrable |
|---|---|---|---|
| 5 décembre | Refaire §§2.2–2.4 à la main puis expliquer le cube en 90 secondes. | Formules, contrôles, script du pilote et protocole fournis. | Une page de preuve que tu peux défendre au tableau. |
| 5–6 décembre | Relire le §3 en cherchant un contre-exemple, notamment en dimension 1. Lire Harris et Drton. | Après décision de lancement, exécuter les contrôles puis E2. | Tableau de rejets, puissance et désaccords appariés. |
| 7 décembre | Confirmer la cible avec l’équipe et vérifier la disponibilité de la branche contenant pc_always. | Adapter la journalisation et le rejeu des tests au code partagé. | Test d’identité affine sur le vrai pipeline. |
| 8–9 décembre | Examiner une arête qui bascule et une vraie arête conservée. Décider si E6 est justifiée. | E3, puis premier E6 seulement si les contrôles passent. | Une figure locale et un tableau de graphes seulement si les données les justifient. |
| 10 décembre | Présenter une hypothèse, un résultat vérifié et une limite. | Préparer les coûts à partir des temps mesurés. | Décision sur la validation, aucune promesse de gain iVAE. |

Le rapport cite **configs/proxy/rq3_invariance.yaml** et **scripts/proxy_sweep.py**. La configuration n’apparaissait pas dans les deux copies locales examinées. Retrouver la branche ou le commit avant E3. Le pilote compagnon est autonome.

**Pour juger la piste après une semaine.** Si l’écart persiste pour des transformations modérées, touche les squelettes et se retrouve sur au moins quelques Z appris, passer à E4–E7. S’il faut des transformations extrêmes ou si les seuls gains viennent d’une chute de puissance, garder la preuve comme contribution limitée au papier commun. Ne pas lancer une grande grille pour tenter de sauver l’hypothèse.
