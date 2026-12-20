# RQ3 · Désaccord entre squelettes appris

À observations X identiques, deux représentations Z qui récupèrent aussi bien les facteurs cachés H conduisent-elles aux mêmes arêtes entre variables observées ? On distingue le R² de récupération de H, la distance de Jaccard entre squelettes et le F1 contre le vrai squelette X–X. Un accord entre deux encodeurs ne suffit pas à établir la justesse du graphe. Les expériences utilisent des simulations et évaluent les adjacences, sans conclusion sur les orientations.

## Point d’entrée pour le framework commun

Le dossier [rq3_fixed_recovery](experiments/rq3_fixed_recovery/) contient une implémentation NumPy de PC-stable avec test de Fisher-Z, seuil 0,01 et profondeur maximale 3. [pc.py](experiments/rq3_fixed_recovery/pc.py) expose les opérations sur les graphes. [evaluate.py](experiments/rq3_fixed_recovery/evaluate.py) montre comment apparier les encodeurs à X et taille d’échantillon fixes. [study.py](experiments/rq3_fixed_recovery/study.py) définit les lots. Le générateur et les entraînements historiques se trouvent dans [le kit du 11 décembre](resultats_rq3_2026-12-14/RQ3_Ruche_2026-12-11/).

Exemple à exécuter depuis `rq3/experiments/rq3_fixed_recovery/` avec deux matrices latentes de plein rang après centrage. Les lignes doivent désigner les mêmes observations dans le même ordre. Le graphe est un ensemble de paires d’indices ordonnées `(i, j)` avec `i < j`.

```python
from pc import distance, gram, skeleton

def compare_encoders(X, Z_a, Z_b):
    n = len(X)
    baseline = skeleton(gram(X), n, rank=0)
    a = skeleton(gram(X, Z_a), n, rank=Z_a.shape[1])
    b = skeleton(gram(X, Z_b), n, rank=Z_b.shape[1])
    return baseline, a, b, distance(a, b)
```

La distance vaut zéro pour deux squelettes identiques. En simulation, `score(a, truth)["f1"]` utilise le squelette vrai au même format. La réorientation du résidu et le miroir nécessitent H. Ils servent à tester le mécanisme en simulation. Les scripts historiques utilisent des modules locaux homonymes, dont deux fichiers `pc.py`. Lancer chaque expérience dans son propre processus.

## Retrouver les expériences et les résultats

| Étape | Code et résultats | Rôle |
|---|---|---|
| 3 décembre | [Grille et variantes](resultats_rq3_2026-12-03/README.md) | 20 mondes, PC sur X, oracle H, ACP, VAE et iVAE. Le diagnostic de fuite sur ces mêmes mondes est un contrôle auxiliaire de RQ3. |
| 11–14 décembre | [Invariance et alignement](resultats_rq3_2026-12-14/README.md) | Cisaillement, Fisher-Z, KCI, alignement, réintroduction du résidu et rejeu des décisions. |
| 19 décembre | [Miroir](experiments/rq3_mirror/rq3/summary.csv) et [paires naturelles](experiments/rq3_mirror/native/summary.csv) | Comparer la réflexion du résidu à des paires d’encodeurs sans transformation. |
| 19 décembre | [Géométrie](experiments/rq3_geometry/README.md) | Angles, voisinages, transformations et chemins à extrémités fixées. |
| 19 décembre | [Récupération fixe](experiments/rq3_fixed_recovery/README.md) et [tables](experiments/rq3_fixed_recovery/tables/) | Comparer réorientation, seconde mesure, couplage, vote et projection partielle. |

L’unité statistique est le monde. Les analyses de décembre réutilisent les mêmes 80 mondes d’archive. Les 48 mondes supplémentaires de récupération fixe sont distincts. Les paires et les répétitions d’un même monde sont dépendantes.

## Vérifier la copie Git

Depuis la racine du dépôt, avec Python 3.12 et NumPy, la commande suivante vérifie les grilles, les contrôles du miroir, les 24 contrastes historiques de F1, le rejeu, la géométrie et les tests unitaires. Elle ne lance aucun entraînement et ne requiert aucune archive externe.

```bash
python rq3/verify.py
```

Pour reconstruire les résumés à partir des CSV de récupération fixe sans modifier les tables publiées, lancer depuis la racine dans un dossier de travail neuf. NumPy 2.2.6 est la version de référence de ce lot.

```bash
cd rq3/experiments/rq3_fixed_recovery
python -c "import shutil; shutil.copytree('tables', 'work_copy')"
python run.py --tables-only --out work_copy
```

Les guides d’origine décrivent aussi des livraisons ZIP. Dans le dépôt, les dossiers sont déjà en place, à l’exception des deux grilles synthétiques du 3 décembre, dont le guide fournit la commande d’extraction. Les poids, caches d’entraînement et l’archive de latents du 14 décembre restent externes. Le [fichier SHA-256](resultats_rq3_2026-12-14/residu/rq3_latents_20261214.tar.sha256) identifie l’archive nécessaire pour recalculer les squelettes des 80 mondes. Pour le miroir, depuis `rq3/experiments/rq3_mirror/`, fournir son chemin en premier argument à `reflection.py` et à `native.py`, avec des dossiers de sortie distincts.

```bash
python reflection.py /chemin/rq3_latents_20261214.tar --out work/mirror
python native.py /chemin/rq3_latents_20261214.tar --out work/native
```

## Provenance

Les résultats et programmes viennent des commits `af49b05`, `e87e916` et `8fa8159` de `experiments/paul`. Seuls le miroir et les appariements naturels ont été extraits du lot de diagnostics partagé entre plusieurs questions. Les deux scripts initiaux `rq3_pilot.py` et `rq3_ruche.py` proviennent du kit de lancement du 2 décembre, prévu pour la base commune `d7615f1`. Les chemins de lancement du pilote ont été adaptés à ce dossier. Le code de vérification et ce guide accompagnent l’extraction. Ce travail a bénéficié d’une assistance par IA.
