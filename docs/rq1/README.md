# RQ1 : confusion résiduelle (mécanisme M1)

Responsable : Xavier. Question : à qualité de proxy fixée R²(H | ẑ), le taux d'arêtes parasites entre paires confondues augmente-t-il avec N ?

## Documents

| Fichier | Contenu |
|---|---|
| `rapports/Projet_iVAE_resultats_novembre.pdf` | Rapport sur tous les résultats de novembre : expérience 1, choix de u, étude synthétique de l'équipe, étape 1 (LRpS), diagnostic M1/M2, premiers résultats RQ1 |
| `recap_projet_3dec.md` | Récapitulatif du projet du lancement à la RQ1 (présentation du 3 décembre), dont les résultats de l'étape 1 |
| `rapports/RQ1_rapport_02dec_FR.pdf`, `RQ1_report_02dec_EN.pdf` | Rapport du 2 décembre : effet en N, forme close de ρ_res, qualité critique, remèdes (oracle bruité) |
| `rapports/RQ1_update_12dec_EN.pdf`, `RQ1_mise_a_jour_12dec_FR.pdf` | Mise à jour : correction par la variance a posteriori sur proxys appris (iVAE neuronal compris), facteur 4, points à vérifier avec la RQ2 |
| `rapports/RQ1_report_10dec_EN.pdf`, `RQ1_rapport_10dec_FR.pdf` | Rapport détaillé du 10 décembre, pistes exploratoires comprises (bruit structuré, robustesse, LRpS) |
| `rapports/RQ1_en_clair_10dec.pdf` | Version simplifiée pour les réunions |
| `RQ1_resume_pour_RQ3.md` | Résumé des résultats, protocoles et directions, avec les points utiles à la RQ3 |
| `PROTOCOLE.md` | Protocole d'évaluation pré-enregistré (graines 1000 à 1029) |
| `RESULTATS_PROTOCOLE.md` | Résultats du protocole : hypothèses H1 à H6, comparaison aux baselines, test non linéaire |

Statut : les résultats de décembre sont exploratoires (6 à 10 graines). Les résultats du protocole sont dans `resultats/protocole/` : `nonlineaire.csv` complet, `principal.csv` à 943 tâches sur 1 080 (à compléter quand Ruche rouvre).

## Résultats bruts

| Dossier | Contenu |
|---|---|
| `resultats/debut_decembre/` | balayages du rapport du 2 décembre : `rq1_courbe` (effet de N), `rq1_ivae` (proxys appris), `rq1_fci`, `rq1_residual_confounding`, `rq1_force`, `rq1_corrections`, `rq1_prediction` (runs et configs) |
| `resultats/protocole/` | protocole pré-enregistré : `principal.csv`, `nonlineaire.csv` et les sorties de `analyse_protocole.py` |
| `resultats/` (racine) | expériences de décembre (une par script de `scripts/rq1/`) |

## Scripts (`scripts/rq1/`)

Les scripts du 2 décembre sont dans `scripts/` (`rq1_formule.py`, `rq1_prediction.py`, `rq1_corrections.py`, `rq1_fci_bidirigees.py`, `figure_rq1*.py`), avec les configs `configs/proxy/rq1_*.yaml` lancées par `scripts/proxy_sweep.py`. Ceux de décembre sont dans `scripts/rq1/` et s'importent entre eux : les lancer depuis ce dossier.

| Script | Rôle | Sortie (`docs/rq1/resultats/`) |
|---|---|---|
| `rq1_proxy_appris.py` | générateur léger, PC squelette, mesures ; oracle bruité contre analyse factorielle | `proxy_appris.csv` |
| `rq1_correction_apprise.py` | correction par la variance a posteriori, iVAE linéaire exact (EM), générateur de l'équipe | `correction_apprise.csv` |
| `rq1_facteur4.py` | trace des ensembles testés par PC, explication du facteur 4 | `facteur4.csv` |
| `rq1_correction_ivae_neuronal.py` + `rq1_neuronal.sbatch` | même expérience avec l'iVAE neuronal de l'équipe (Ruche) | `correction_ivae_neuronal.csv` |
| `rq1_directions.py` | pistes exploratoires : bruit structuré, sensibilité de la correction, nombre de latents | `directions.csv` |
| `rq1_bruit_structure_neuronal.py` + `rq1_structure.sbatch` | bruit structuré appliqué à l'iVAE neuronal par blanchiment (Ruche) | `bruit_structure_neuronal.csv` |
| `rq1_robustesse.py` + `rq1_robustesse.sbatch` | robustesse : mécanismes linear, additive, mlp ; rôles de u A, B, D, E | `robustesse.csv`, `robustesse_neuronal.csv` |
| `rq1_protocole.py`, `lrps.py`, `analyse_protocole.py`, `hyperparametres.json`, `rq1_protocole_*.sbatch` | protocole pré-enregistré, baseline LRpS, analyse statistique | `dev.csv` (réglage), puis `principal.csv`, `nonlineaire.csv` |
| `figure_*.py` | figures FR et `_en` | `docs/rq1/figures/` |

Sur Ruche : `module load anaconda3/2023.09-0/none-none`, `source activate /gpfs/workdir/francoisx/envs/ivae`, puis `sbatch <fichier>.sbatch` depuis `scripts/rq1/`.
