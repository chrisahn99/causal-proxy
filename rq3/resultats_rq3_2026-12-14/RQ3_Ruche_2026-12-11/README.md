# Microbio RQ3 · Latents appris et invariance du squelette

Chaque comparaison conserve le jeu de données, l’encodeur, les lignes de reconstruction et le DAG. PC-stable recherche les adjacences X–X en imposant le bloc latent entier dans chaque test. Les deux sorties principales sont la distance de Jaccard sous cisaillement et la variation du rappel des vraies arêtes. Les scripts n’utilisent que des données synthétiques.

## 1. Transfert depuis PowerShell

```powershell
$ruche = "$env:USER_RUCHE@ruche.mesocentre.universite-paris-saclay.fr"
scp "$HOME\Downloads\RQ3_Ruche_2026-12-11.zip" "${ruche}:~/"
ssh $ruche
```

Renseigner USER_RUCHE avec son identifiant ou utiliser un alias SSH. Le chemin suppose que le ZIP est dans Téléchargements. Avec un clone Git sur Ruche, on peut sauter le transfert et la décompression en affectant à KIT le chemin absolu de ce dossier.

## 2. Préparation et pilote sur Ruche

```bash
conda activate microbio
export MICROBIO_PYTHON="$(command -v python)"
export BASE="/gpfs/workdir/$USER/microbio"
export KIT="$BASE/RQ3_Ruche_2026-12-11"
export OUT="$BASE/resultats_rq3_20261211"
mkdir -p "$BASE" "$OUT/logs"
unzip -n "$HOME/RQ3_Ruche_2026-12-11.zip" -d "$BASE"
python "$KIT/campaign.py" preflight &&
  pilot_job=$(bash "$KIT/submit.sh" pilot core "$OUT")
echo "$pilot_job"
squeue -j "${pilot_job%%;*}"
```

Le prévol principal importe NumPy, SciPy, PyTorch et PyYAML. Pour KCI, vérifier aussi `python "$KIT/campaign.py" preflight --part kci`. KCI utilise le paquet `causal-learn`, le noyau gaussien par défaut, une largeur médiane et l’approximation Gamma. Le code consigne la version utilisée. Si Ruche demande un compte Slurm explicite, définir `RQ3_ACCOUNT` avant la soumission.

```bash
sacct -j "${pilot_job%%;*}" --format=JobID,State,Elapsed,MaxRSS,ExitCode
tail -n 40 "$OUT/logs/pilot-core-${pilot_job%%;*}_0.out"
python "$KIT/campaign.py" status --stage pilot --out "$OUT"
python "$KIT/campaign.py" summarize --stage pilot --out "$OUT"
```

Quand le pilote principal affiche 5/5, lancer le volet KCI de trois mondes à 10 variables, trois tâches séparées qui relisent les latents du pilote.

```bash
python "$KIT/campaign.py" preflight --part kci
kci_pilot=$(bash "$KIT/submit.sh" pilot kci "$OUT")
echo "$kci_pilot"
sacct -j "${kci_pilot%%;*}" --format=JobID,State,Elapsed,MaxRSS,ExitCode
```

## 3. Campagne et confirmation

Comparer le cisaillement 0,5 à la représentation native, puis le rappel sur les mêmes mondes. Le cisaillement 0,1 sert de contrôle de dose. Examiner les temps du pilote, surtout KCI, avant d’élargir. Pour la décision de méthode, la roadmap propose au moins 30 % de réduction relative de la distance de Jaccard de référence et moins de 5 points de perte de rappel, avec un contrôle de calibration. Les 5 mondes renseignent le mécanisme et le coût. Les intervalles par strate deviennent exploitables dans le lot principal.

```bash
python "$KIT/campaign.py" summarize --stage pilot --part kci --out "$OUT"
main_job=$(bash "$KIT/submit.sh" main core "$OUT")
echo "$main_job"
# Une fois le lot principal terminé
python "$KIT/campaign.py" summarize --stage main --out "$OUT"
main_kci_job=$(bash "$KIT/submit.sh" main kci "$OUT")
echo "$main_kci_job"
# Une fois le volet KCI terminé
python "$KIT/campaign.py" summarize --stage main --part kci --out "$OUT"
# Après fixation du contraste principal et des méthodes à confirmer
confirm_job=$(bash "$KIT/submit.sh" confirm core "$OUT")
echo "$confirm_job"
# Une fois la confirmation principale terminée
python "$KIT/campaign.py" summarize --stage confirm --out "$OUT"
confirm_kci_job=$(bash "$KIT/submit.sh" confirm kci "$OUT")
echo "$confirm_kci_job"
# Une fois KCI terminé
python "$KIT/campaign.py" summarize --stage confirm --part kci --out "$OUT"
```

| Lot | Graphes indépendants | Tâches principales | Entraînements VAE et iVAE | Tâches KCI |
|---|---:|---:|---:|---:|
| Pilote | 5 | 5 | 10 | 3 |
| Principal | 80, 20 par famille et dimension | 240 | 1 440 | 40 |
| Confirmation | 120, 30 par famille et dimension | 360 | 2 160 | 60 |

ER et graphes à niveaux pour le principal. Graphes à hubs et modulaires pour la confirmation. Trois jeux de données pour chaque graphe et trois entraînements par famille de modèle et par jeu dans les deux gros lots. Le noyau KCI utilise 300 lignes, 10 variables, le premier jeu et le premier entraînement sur chaque monde admissible. Ses fichiers contiennent aussi Fisher-Z et les scores normaux de rang, calculés sur ce même sous-ensemble. Les tests linéaires utilisent 300 et 1 200 lignes emboîtées dans les gros lots. Utiliser un répertoire de résultats neuf pour tout changement de protocole.

## 4. Calibration, puissance et contre-exemple

Le petit contrôle analytique d’origine est fourni. Le contrôle complémentaire ci-dessous donne des rejets appariés sous indépendance conditionnelle vraie (`beta=0`) et sous deux alternatives (`beta=0.15`, `0.4`). Les tests conditionnent sur le bloc latent complet. Les fichiers `*_summary.csv` donnent les taux et leurs intervalles de Wilson à 95 %. Fisher et les rangs ont 5 000 répétitions chacun. Commencer par 50 pour estimer le coût de KCI. À 1 %, cet effectif ne permet pas une estimation précise des faux rejets de KCI.

```bash
python "$KIT/rq3_pilote.py" --check
for method in fisher rankZ kci; do
  reps=5000
  [[ "$method" != kci ]] || reps=50
  sbatch --partition=cpu_med --cpus-per-task=1 --mem=4G --time=02:00:00 \
    --job-name="rq3-cal-$method" --output="$OUT/logs/cal-$method-%j.out" \
    "$KIT/calibration.slurm" "$KIT" "$OUT" "$method" "$reps"
done
```

## 5. Sorties et reprise

- `latents/*.npz` conserve les blocs natifs, (H), (X), la vérité terrain, les graines et les indices d’entraînement. Les tâches KCI ne réentraînent aucun modèle.
- `metrics.csv` donne F1, rappel, précision, FP/FN, arêtes modifiées et temps par représentation. Le R² est celui d’une sonde linéaire ajustée sur la calibration, évaluée sur les latents natifs des lignes de reconstruction.
- `world_summary.csv` et `paired_contrasts.csv` agrègent d’abord les répétitions à l’intérieur de chaque graphe et rééchantillonnent les graphes. Pour KCI, lire les contrastes dans le sous-dossier `kci`. Un intervalle est vide lorsqu’il n’y a qu’un graphe dans la strate.
- `ci.jsonl.gz` contient les requêtes visitées, le test qui supprime chaque arête et le rejeu de l’union des requêtes à conditionnement identique. Le premier basculement répertorié est le premier dans l’ordre profondeur, paire, ensemble. Une arête se lit avec des indices Python commençant à zéro.

Pour relancer, `status` affiche les indices manquants. Par exemple, `bash "$KIT/submit.sh" main core "$OUT" 4,17,92`. Un résultat publié est réutilisé. Un entraînement publié reste disponible si la phase des graphes dépasse la limite. Le mode `summarize --allow-partial` sert au suivi exploratoire.

## Protocole fixé

Trois causes cachées gaussiennes indépendantes conditionnellement à l’environnement, variance 4 pour une seule cause dans chacun des trois environnements auxiliaires, environnements sans effet direct sur X. Les observations sont générées par un nouveau SCM linéaire du même régime que le contrôle oracle. Le DAG et ses coefficients sont fixes pour chaque monde. On utilise le code d’entraînement iVAE du projet et son mode sans auxiliaire pour le VAE. Les représentations sont les moyennes du posterior. Les hyperparamètres des réseaux sont fixés avant les expériences.

PC-stable calibre au seuil 0,01 et explore jusqu’à trois X supplémentaires. Les rangs sont calculés sur Z uniquement. La rotation et l’inversion pour Fisher, ainsi que l’invariance monotone des rangs, sont des contrôles bloquants. Seuls les squelettes directs X–X sont évalués. Le code isole l’effet des coordonnées en imposant la même information latente pendant chaque comparaison.
