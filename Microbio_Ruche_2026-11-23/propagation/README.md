# Propagation de l’erreur latente

Pour soumettre sur Ruche, suivre `00_COMMENCER.md` à la racine du ZIP. Le pilote demande un cœur CPU et produit son premier lot en une tâche. Le temps de file d’attente dépend de Ruche. Le tableau ci-dessous compte les graphes prévus. Une représentation iVAE dégénérée est enregistrée explicitement si elle empêche le test de Fisher.

| Étape | Question | Tâches Slurm | Par tâche |
| --- | --- | ---: | --- |
| `pilot` | À qualité globale de représentation égale en population, la position de l’erreur affecte-t-elle l’arête Z1–Z3 ? | 3 graines | 9 graphes |
| `sweep` | L’effet varie-t-il avec la taille, la force des arêtes, la topologie et la forme de l’erreur ? | 32 graines × 3 topologies = 96 | 144 graphes |
| `learned` | Retrouve-t-on un effet de la structure de l’erreur avec un véritable encodeur iVAE ? | 4 graines × 4 choix de U = 16 | 3 entraînements et 8 graphes, plus 4 graphes de référence pour les tâches `env` |

## 1. Pilote sur une chaîne connue

Pour chaque ligne, tirer trois innovations gaussiennes standard indépendantes. Poser Z1 = e1, Z2 = Z1 + e2, Z3 = Z2 + e3. Sur les mêmes individus, comparer les trois entrées de PC.

| Entrée | Coordonnée modifiée | Variance du bruit ajouté |
| --- | --- | --- |
| Oracle | Aucune | 0 |
| Médiateur | Z2 | 0,25 × Var(Z2) = 0,50 |
| Feuille | Z3 | 0,25 × Var(Z3) = 0,75 |

Le même tirage de bruit indépendant sert aux deux perturbations. Chaque tâche utilise les 100, 500 puis 2 000 premières lignes d’un même tirage et PC-stable avec Fisher-Z bilatéral au seuil de 5 %. Les tailles sont appariées et emboîtées. Les graines donnent les réplications indépendantes. Le graphe cible est le CPDAG Z1—Z2—Z3. L’orientation de cette chaîne n’est pas identifiable sur données observationnelles avec les hypothèses de PC.

**Point de contrôle exact.** Les deux perturbations ont le même MCC de Pearson en population, (2 + 1/√1,25)/3 ≈ 0,96481. Quand on bruite le médiateur, la covariance conditionnelle de Z1 et Z3 sachant la coordonnée disponible est 0,2 et leur corrélation partielle est 1/√21 ≈ 0,21822. Elle vaut zéro pour la feuille bruitée. Les MCC et les tests observés fluctuent avec l’échantillon. Comparer d’abord le test focal Z1 ⟂ Z3 | Z2, puis l’arête dans le graphe final. PC peut avoir supprimé une arête à un niveau de conditionnement antérieur. Trois réplications servent à vérifier le mécanisme et le pipeline. Le sweep ajoute 32 graines indépendantes par topologie.

## 2. Exploration contrôlée

- `chain3` reproduit la chaîne. `collider3` est Z1 → Z2 ← Z3, où Z2 est un collider. Le terme `noise_endpoint` vise ici une source. `branch8` ajoute au motif chaîne cinq nœuds d’un DAG d’Erdős–Rényi de Chris, avec des branches partant de Z1. Z3 reste une feuille.
- Par graine et topologie, la matrice des coefficients est multipliée par 0,4 puis 1. Les mêmes innovations et le même bruit univarié servent aux deux intensités, à toutes les perturbations et aux trois tailles. Les graines du sweep commencent à 100.
- Les dix entrées sont l’oracle, deux positions de bruit indépendant avec trois rapports de variance (0,0625, 0,25 et 1), une transformation affine du milieu (signe et échelle), une transformation cubique croissante de ce même nœud et une rotation de 20 degrés des coordonnées 2 et 3 standardisées en population.
- Toutes passent par Fisher-Z aux seuils de 1 % et 5 %. L’oracle et la cubique sont aussi testés après transformation des rangs marginaux en quantiles gaussiens. Cette comparaison distingue une perte de validité du test linéaire d’un changement d’indépendance conditionnelle sous reparamétrisation monotone. L’hypothèse de copule gaussienne se justifie pour ces deux entrées contrôlées.
- Chaque entrée est comparée à la structure des **latents vrais**. `target_dag` garde le sens générateur, `target_cpdag_endpoints` la classe d’équivalence. Pour le signal de qualité, la corrélation de référence après perturbation, le MCC et les matrices de tests sont enregistrés avant toute décision d’analyse.

## 3. Pont avec un iVAE effectivement appris

Le générateur générique de Chris simule six variables observées X, deux causes cachées H, huit environnements U et des mécanismes linéaires gaussiens. Pour chaque graine, on apprend le modèle de Chris avec les environnements informatifs (`env`), leur coarsening à deux modalités (`env_coarse`), un lot artificiel indépendant (`batch`) ou aucun auxiliaire. Pour chaque U, essayer k ∈ {1, 2, 4}, avec les mêmes lignes et la même graine d’optimisation.

1. Parmi 6 000 individus simulés, réserver 400 individus de l’environnement e00 à PC et 160 autres de cet environnement à la calibration. L’environnement est constant pendant la découverte pour éviter la dépendance que crée le mélange des environnements.
2. Ajuster l’encodeur sur 1 800 autres individus issus de plusieurs environnements. Le code de Chris prélève ses 10 % de validation à l’intérieur de ces 1 800. Les tableaux et normalisations propres au générateur de Chris sont créés une seule fois, en amont des découpages. Le choix d’époque ne voit pas les lignes PC.
3. Sur les 400 lignes, lancer PC sur X, [X,H] et [X,L] avec L les moyennes postérieures estimées. Les deux références sont calculées une fois par graine, dans sa tâche `env`. La cible commune est **le squelette des arêtes directes entre X**, sous-graphe des six premiers nœuds. Le graphe complet et ses marques d’orientation restent disponibles pour inspection. Les projections dirigée et bidirigée et le squelette du MAG sur X sont aussi conservés dans `worlds.jsonl` pour une comparaison future en présence des causes cachées.
4. Quand k = 2, apparier L et H par affectation hongroise sur les 160 lignes de calibration. Pour chaque H standardisé, construire une approximation rH + √(1−r²)e où r est la corrélation absolue calibrée et e un bruit indépendant. Lancer PC sur [X,approximation] sur les mêmes 400 individus. Le MCC observé sur ces individus est enregistré. Pour k différent de 2, le MCC ne moyenne que les coordonnées appariées. Les indices et les deux dimensions sont enregistrés.

Le pilote cible les arêtes entre Z. Dans ce pont, H représente des causes cachées communes de X, et on mesure la reconstruction des arêtes **entre X**. Les modèles apprennent à partir de X, ce qui peut produire des erreurs dépendantes de X, y compris sur individus tenus à part. Le contrôle gaussien permet de confronter cette géométrie à une erreur indépendante de qualité calibrée. Les deux protocoles ont des cibles différentes dans leur table `worlds`.

## Sorties brutes et jointures

Une tâche publie `STAGE/task_NNN/` seulement après écriture de ses résultats. La relancer valide les empreintes avant de la sauter. Le code, les graines et les versions sont traçables dans `complete.json`. Utiliser un nouvel emplacement de sortie pour une version modifiée du protocole.

| Fichier | Une ligne ou une entrée par… | Champs à ouvrir en premier |
| --- | --- | --- |
| `worlds.jsonl` | SCM et intensité | `world_id`, noms, vérité et type de cible |
| `representations.jsonl` | perturbation ou représentation | `repr_id`, `world_id`, `kind`, qualité de récupération, covariance de population ou historique iVAE |
| `graphs.jsonl` | entrée de PC × seuil × échelle | `graph_id`, `repr_id`, `status`, `names`, `endpoint_matrix`, `target_indices`, corrélations empiriques, tests focaux |
| `ci.jsonl.gz` | graphe | `graph_id`, puis requêtes uniques réellement consultées [i, j, indices du conditionnement, p-value] |
| `draws.npz` | tâche | innovations et bruit contrôlés, ou indices des trois partitions, vérités et latents appris pour le pont |
| `complete.json` | tâche | tâche, versions, empreintes SHA-256, nombre de graphes et de requêtes |

Indices de colonnes à partir de 0. Pour une arête i → j, le couple des entrées [i,j] et [j,i] de `endpoint_matrix` vaut (−1,+1). Une arête non orientée vaut (−1,−1), une absence (0,0). Les marques brutes de causal-learn conservent aussi les conflits éventuels. Le DAG générateur, lui, utilise A[i,j] = 1 pour i → j. Les tests focaux sont toujours calculés, même lorsqu’une requête ne figure pas parmi celles que PC a effectivement visitées.

## Exécution d’une tâche sur un nœud alloué

Depuis la racine décompressée et avec l’environnement Python du projet activé, remplacer `$DEST` par la racine de sortie du volet propagation. Les commandes de soumission ordonnées sont dans le guide principal.

```bash
python propagation/run.py plan --stage pilot
python propagation/run.py run --stage pilot --task 0 --out "$DEST"
python propagation/run.py status --stage pilot --out "$DEST"
```

Pour la première discussion, rapporter les quatre fichiers textuels `worlds.jsonl`, `representations.jsonl`, `graphs.jsonl` et `complete.json` de `pilot/task_000`. Le fichier `ci.jsonl.gz` donne le détail de la recherche. La première tâche du pont appris est `learned/task_000` et contient ses deux références.

## Code réemployé

Sous `chris_src` figurent huit fichiers de `src/cei_ivae` du dépôt local `2026-ivae-chris`, branche `experiments/chris` au commit `23fa9a9dc7fc248367e7402e96f5336ab7daac8e`. Les imports relatifs et les fonctions sources sont conservés. Les sous-paquets sélectionnés sont chargés sous un nom privé pour que le Python de la branche Paul puisse rester en place.

- `causal/pc.py` et `metrics.py` fournissent le PC stable de causal-learn et l’appariement des latents.
- `synthetic/graphs.py` et `synthetic/scm.py` fournissent le DAG aléatoire et le SCM avec environnements et causes cachées.
- `models/{__init__.py,ivae.py}`, `training.py` et `utils.py` fournissent l’iVAE et son entraînement. La branche contient aussi le précédent `synthetic_microbiome/scripts/proxy_quality_curve.py` de Chris, où l’erreur est un bruit indépendant sur des causes cachées et la cible est le graphe de X.

Le pilote et le sweep requièrent NumPy, SciPy et causal-learn avec ses dépendances. La copie locale du projet utilise causal-learn 0.1.4.8. Le pont ajoute Pandas, PyTorch et PyYAML. Les trois étapes sont CPU.
