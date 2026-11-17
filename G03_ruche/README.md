# G03 — pilote et corpus CPU
50 paires dataN.npy / DAGN.npy, N=1..50. Chaque table : 1000 lignes x 10 variables. Références : DAG binaires acycliques, entre 4 et 18 arêtes. data1 possède 10 arêtes de référence. Ordre des colonnes conservé : x0..x9. Les fichiers NPY en ordre Fortran ont été décodés en tenant compte de cet ordre; aucun transpose des observations.
Les références restent séparées des tables et ne sont jamais des entrées d'apprentissage. Les manifests explicites évitent de prendre les CSV de référence pour des datasets.
Aucune variable auxiliaire fournie : aux none est un VAE non identifiable, suivi de PC sur observations et latents. Ce n'est ni GraN-DAG ni une reproduction des résultats de l'article, ni un PC sur les seules observations. Standardisation uniquement; fisherz constitue une baseline linéaire sur ces données PNL non linéaires.
Convention des références : DAG[i,j] non nul signifie xi -> xj, convention d'adjacence dirigée NetworkX utilisée par les outils de métriques du dépôt GraN-DAG.
Sources : https://raw.githubusercontent.com/kurowasan/GraN-DAG/master/gran_dag/data.py et https://raw.githubusercontent.com/kurowasan/GraN-DAG/master/gran_dag/utils/metrics.py
Le chargeur officiel associe explicitement dataN.npy à DAGN.npy. Les fichiers locaux ont été contrôlés en structure, pas comparés octet par octet aux originaux distants.

## Commandes Ruche
Décompresser le dossier G03_ruche à la racine du pipeline. Activer l'environnement microbio comme pour B03.
python G03_ruche/run_cpu.py --dry-run
sbatch G03_ruche/submit_cpu.slurm

Après succès du pilote :
python G03_ruche/run_cpu.py --all --dry-run
sbatch G03_ruche/submit_cpu.slurm --all

cpu_med, 2 CPU, 8 Go, plafond 2h, aucun GPU. Le mode all traite les 50 paires séquentiellement avec une graine et un réglage, en sautant les succès déjà présents; ce n'est pas une grille exhaustive. Ne pas lancer le pilote et all simultanément sur les mêmes sorties.
Sorties : G03_ruche/results/graphs/<dataset>/<run>/
evaluation.json contient les scores skeleton et directed. Les latents sont exclus. Les arêtes non orientées comptent seulement pour le squelette; le rappel dirigé pénalise les orientations non résolues, sans correction d'équivalence CPDAG.
Le job évalue automatiquement les succès à la fin. Relance manuelle : python G03_ruche/evaluate.py
Les diagnostics et erreurs sont dans meta.json et G03-JOBID.log.
Données vérifiées localement; syntaxe des scripts contrôlée. Entraînement complet non testé ici (PyTorch absent). API adaptée au ZIP fourni; version distante non inspectée.
