# RQ3 · Géométrie du conditionnement latent

Ce kit accompagne la note de recherche du 19 décembre 2026. Il réunit les scripts et les résultats calculés à partir du lot principal de RQ3. Le corpus brut et les modèles ne sont pas redistribués. Les programmes n’ouvrent aucun fichier de la réserve de confirmation. Les idées et les calculs sont documentés dans la note, et le travail a bénéficié d’une assistance par IA.

## Vérification rapide sans les anciens latents

Décompresser l’archive dans un dossier de travail. Utiliser Python 3.12 et NumPy 2.3.5. Les commandes sont à lancer dans le dossier contenant ce fichier. Les résumés CSV sont réécrits lors d’une nouvelle exécution. Conserver le ZIP intact pour la comparaison.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m pip install -r requirements.txt
python verify.py
python evaluate.py
python nonlinear.py
python paths.py
python average.py
```

Le test sans données vérifie l’exemple avec deux variables et un latent, l’invariance par changement de base, les identités du témoin et les comptes de transitions. Les quatre scripts suivants recalculent les résumés à partir des lignes de résultats fournies.

## Reproduire sur les latents archivés

Définir le chemin de l’archive locale de l’équipe, puis lancer les commandes suivantes. Le premier calcul peut être limité aux quatre premières tâches de contrôle avec l’option --quick. Ce mode écrit dans un sous-dossier mini et ne suffit pas aux résumés globaux.

```powershell
$archive = 'chemin/vers/rq3_latents_20261214.tar'
python geometry.py $archive
python evaluate.py
python nonlinear.py $archive
python paths.py $archive
python average.py $archive
python verify.py $archive
```

L’empreinte SHA-256 attendue est `63513aa883744086d2a9b1d796a4f8c25eb45a855091793d04476d752b4ca3ec`. Le dernier calcul compare 56 squelettes par trois implémentations sur les tâches 0, 15, 60, 75, 120, 135, 180 et 195. Les chiffres du premier calcul sont conservés dans resultats/verification.json. Les derniers chiffres peuvent varier avec la bibliothèque d’algèbre linéaire et les règles de départage des voisins.

## Protocoles et correspondance des tables

Les quatre notes ci-dessous documentent l’ordre des essais. Le lot principal a déjà servi au projet, et aucune de ces analyses n’est confirmatoire.

| Ordre | Note | Fichiers dans resultats | Contenu |
| --- | --- | --- | --- |
| 1 | Protocole.md | pairs, groups, predictions, worlds, tables, checks | Angles, contrôles et prédiction sur des lignes disjointes |
| 2 | Controle.md | control_pairs, control_predictions, control_tables | Mesure de voisinage simulée à angles fixés, contrôle non linéaire et deuxième séparation |
| 3 | Chemins.md | paths, paths_hidden, path_tables | Comparaison au milieu de deux trajectoires. Une ligne par paire de réseaux |
| 4 | Moyenne.md | average, average_tables | Moyenne des deux matrices résiduelles et comparaison à PC sur X |

- Les tâches 0 à 239 sont groupées par trois tirages d’un monde. Dans chaque tâche, trois paires de réseaux distincts sont évaluées. Les 720 observations ne sont donc pas indépendantes. Les intervalles utilisent des tirages de mondes, stratifiés par famille et dimension.
- Pour chaque paire de réseaux, les métriques J0 et J1 désignent la distance de Jaccard des squelettes sur les deux lots de lignes. La mesure rx est la moyenne quadratique des écarts de corrélations résiduelles hors diagonale, exprimée en racine carrée. La mesure knn10 est la fraction de dix voisins remplacés après blanchiment.
- Dans les comparaisons de chemins, count désigne le nombre d’adjacences qui ont le même statut aux deux extrémités et en changent au milieu. Les colonnes fix et wrong séparent les corrections des erreurs créées. Une transition observée au milieu peut améliorer la justesse. Les chemins entiers ne sont pas discrétisés dans le pilote.
- Les témoins utilisent les observations X. Ils ne constituent pas une nouvelle représentation apprise. La construction ne nécessite pas les H. Les F1 et les colonnes fix et wrong demandent le vrai squelette X–X, connu ici par simulation.
- La méthode de facteurs projetés utilise un milieu qui reste réalisable avec trois colonnes latentes. La moyenne statistique de référence ne satisfait pas cette propriété dans les 720 cas. La profondeur de PC est limitée à 3 et le niveau nominal de Fisher est 1 %. La moyenne garde le même seuil par convention de comparaison.
- Le manifeste permet de contrôler les fichiers fournis avant tout recalcul. Les chemins de sortie sont relatifs. Aucune connexion réseau, aucun GPU ni nouvel entraînement n’est nécessaire après installation de NumPy.
