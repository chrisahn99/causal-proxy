# Microbio · Expériences de diagnostic du 19 décembre 2026

Ce dossier accompagne la note de stratégie. Il contient les nouvelles analyses et leurs sorties, sans copie du dépôt de l’équipe, de poids de réseau ni d’observations individuelles. Les résultats d’origine de RQ1 et RQ2 sont référencés dans la note, page 16. Les simulations n’ont besoin que de NumPy. Elles ne constituent pas une validation sur un microbiote réel.

## Démarrage

Décompresser l’archive, ouvrir un terminal dans le dossier contenant ce fichier et utiliser un environnement Python dédié. Version testée sous Windows avec Python 3.12.14 et NumPy 2.3.5 sur CPU. Les commandes suivantes sont écrites pour PowerShell. Le réglage à un fil évite le surcoût des petits calculs matriciels.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -m pip install -r requirements.txt
python verify.py
```

Le contrôle rapide lit les résultats fournis et refait plusieurs calculs. Il vérifie le miroir, la fuite, 18 squelettes avec une implémentation indépendante par inversion, 135 masques PPCA et le contraste principal. Le fichier verification.json contient en plus le contrôle de l’historique de RQ3 exécuté avec le CSV du dépôt.

## Reproduire le résultat central des pages 10 et 17

```powershell
python extension.py
python blocks.py
python verify.py
```

Ces deux premières commandes réécrivent leurs CSV. Conserver l’archive intacte pour la comparaison. Les légers écarts numériques entre bibliothèques d'algèbre linéaire et des décisions proches des seuils peuvent changer certains résultats. Les scripts ne modifient pas le dépôt de recherche.

- Le plan interne dans plan_extension.md a été fixé après les essais ER et avant la réplication des deux autres familles. Il ne s’agit pas d’un préenregistrement externe. Les 120 mondes sont simulés à partir des graines du script, sans fichier à télécharger.
- Dans extension/results.csv, sélectionner family = all, field = diff_f1. Les lignes c = 5 et c = 12 comparent l'exclusion stricte avec et sans V, à modèle et monde identiques. La ligne c = 5-12 est la première moyenne moins la seconde. La colonne gain_pc du fichier scores compare la variante corrigée à PC seul.
- Le contrôle exploratoire de protocol_blocks.md réemploie ces mêmes mondes. Le fichier blocks/scores.csv donne le modèle complet et trois partitions par monde. Le fichier blocks/worlds.csv moyenne d’abord les partitions. Dans blocks/results.csv, le champ blocks_minus_strict correspond à l’effet de V par blocs moins l’effet de V pour la paire seule. Aucune partition n’est traitée comme un nouveau monde.

## Refaire les autres calculs synthétiques

```powershell
python moments.py --pairs
python moments.py --start 4200 --count 30 --out fresh
python graphs.py
python graphs.py --n 1000 --out graphs1000
python fitted.py
python strict.py
python path_pc.py
python verify.py
```

| Dossier | Objet | Où regarder |
| --- | --- | --- |
| t5, fresh | Requêtes de population, paramètres et parents connus | tables.csv par type de paire, worlds.csv par monde, checks.json pour les identités |
| graphs, graphs1000 | Graphes ER avec proxy exact et données finies emboîtées | scores.csv et contrasts.csv à tailles 5 000 et 1 000 |
| fitted | PPCA ajustée sur toutes les colonnes, masquage à l’encodage | masked_both ajoute D et V, fallback compte les replis sur V seul |
| strict | PPCA réestimée après suppression de chaque paire, 90 mondes ER | contrasts.csv à tailles 1 000 et 5 000 |
| paths | Chemin en t et recherche numérique des racines | scores.csv et paths.json, tolérances dans path_pc.py |

Les résultats de population dans t5 proviennent d'une réimplémentation du générateur de l'équipe. Les scripts ne lancent ni entraînement d’iVAE ni algorithme LRpS. Le plan pour cette étape est à la page 13 de la note.

## Rejouer l’axe A avec les latents existants

Les lignes de métriques sont livrées dans rq3 et native. Pour les recalculer, fournir l’archive locale de l’équipe. L’empreinte attendue est `63513aa883744086d2a9b1d796a4f8c25eb45a855091793d04476d752b4ca3ec`. Les scripts vérifient son intégrité et ne chargent que les 240 fichiers du lot principal sous main/latents. Ils laissent la réserve de confirmation à part.

```powershell
$archive = 'chemin/vers/rq3_latents_20261214.tar'
python reflection.py $archive --quick --out rapide
python reflection.py $archive --out rq3
python native.py $archive --out native
python verify.py --core 'chemin/vers/resultats_rq3_2026-12-14/contrastes/core_paired_contrasts.csv'
```

La dernière commande est optionnelle et utilise le CSV de la branche experiments/paul au commit ff54586. Elle compare 24 écarts de F1 historiques. Le miroir utilise H, inaccessible sur les observations réelles. Sa fonction est de tester si R² et fuite suffisent à fixer le squelette. Les appariements naturels ne transforment aucune représentation.

## Conventions

- L’unité statistique est le monde, qui fixe le graphe et les paramètres. Les répétitions disponibles dans un monde sont moyennées avant le rééchantillonnage. Les intervalles sont descriptifs, sans correction de multiplicité.
- La cible du F1 est le squelette des arcs directs X–X. Une cause cachée commune est définie par deux charges directes non nulles sur un même facteur. Les colonnes fp_conf et fp_other décomposent les faux positifs. Les différences de catégorie ne prouvent pas le mécanisme de chaque erreur.
- PC-stable emploie la corrélation partielle de Fisher au seuil nominal de 1 %, profondeur 3 en général, 2 pour le petit prototype de sensibilité. Le niveau effectif après modification de covariance n'est pas garanti.
- Les masques stricts et les masques par blocs s’appliquent à l’ajustement et à la prédiction. Le modèle commun masqué de fitted.py retire les variables uniquement pour produire la représentation. Les générateurs et les protocoles ne sont pas interchangeables.
- Le fichier MANIFEST.sha256 décrit les fichiers originaux de l’archive avant recalcul. Les scripts, les analyses nouvelles et la note ont été produits avec l’assistance d’une IA. Avant toute soumission, faire réexaminer les preuves et les sorties par les coauteurs, rédiger le texte initial de façon humaine et respecter les déclarations prévues dans l’appel IJCAI 2027.
