"""Etape 2 : peut-on savoir, sans la verite, s'il faut deconfondre ?

Pour chaque jeu de --racine, on calcule des diagnostics qui n'utilisent que X :
  part_vp2       : part de variance des 2 premieres valeurs propres de la correlation
  ecart_spectral : plus grand rapport lambda_i / lambda_(i+1) parmi les 5 premieres
  corr_abs_moy   : correlation absolue moyenne entre variables
  densite_pc     : nombre d'aretes trouvees par PC seul / nombre de variables
  rang_lrps      : rang de la confusion choisi par LRpS (lu dans les resultats)
  r2_latents_vae : part de variance de X expliquee hors echantillon par les latents
                   du VAE (sans u), lue dans les resultats (methode residus_nl)
et on les compare au gain reel de la deconfusion par rapport a PC seul :
  gain_ivae = F1(residus_nl[ivae], u = env) - F1(pc_seul)
  gain_lrps = F1(lrps_pc) - F1(pc_seul)
Pour chaque diagnostic : correlation de Spearman avec le gain, AUC pour predire
"gain > 0", meilleur seuil (indice de Youden) et taux de bonnes decisions a ce seuil,
avec validation croisee par graphe (seuil choisi sans le graphe teste).

Usage :
  python scripts/diagnostics_etape2.py --racine data/etape2 --resultats results/etape2/resultats_avec_gains.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

DIAGNOSTICS = ["part_vp2", "ecart_spectral", "corr_abs_moy", "densite_pc", "rang_lrps", "r2_latents_vae"]


def diagnostics_donnees(dossier):
    observees = list(pd.read_csv(dossier / "truth_adjacency.csv", index_col=0).columns.astype(str))
    X = pd.read_csv(dossier / "data.csv")[observees].to_numpy(dtype=float)
    C = np.corrcoef(X, rowvar=False)
    vp = np.sort(np.linalg.eigvalsh(C))[::-1]
    p = len(vp)
    hors_diag = np.abs(C[~np.eye(p, dtype=bool)])
    return {
        "p": p,
        "part_vp2": float(vp[:2].sum() / p),
        "ecart_spectral": float(max(vp[i] / vp[i + 1] for i in range(5))),
        "corr_abs_moy": float(hors_diag.mean()),
    }


def seuil_youden(x, y):
    fpr, tpr, seuils = roc_curve(y, x)
    return seuils[np.argmax(tpr - fpr)]


def evaluer(tableau, diagnostic, cible):
    t = tableau[[diagnostic, cible, "source_dataset"]].dropna()
    y = (t[cible] > 0).astype(int).to_numpy()
    x = t[diagnostic].to_numpy()
    res = {"diagnostic": diagnostic, "cible": cible, "n": len(t), "part_gain_positif": round(y.mean(), 2)}
    if len(t) < 6 or y.min() == y.max():
        return res
    rho, p = spearmanr(x, t[cible])
    auc = roc_auc_score(y, x)
    sens = 1 if auc >= 0.5 else -1  # un diagnostic peut predire le gain dans l'autre sens
    seuil = seuil_youden(sens * x, y)
    # validation croisee par graphe : seuil appris sur les autres graphes
    bonnes = []
    for graphe in t["source_dataset"].unique():
        test = (t["source_dataset"] == graphe).to_numpy()
        if y[~test].min() == y[~test].max():
            continue
        s = seuil_youden(sens * x[~test], y[~test])
        bonnes += list(((sens * x[test]) >= s).astype(int) == y[test])
    res.update({"spearman": round(rho, 2), "p_spearman": round(p, 4), "auc": round(max(auc, 1 - auc), 2),
                "sens": "plus grand = deconfondre" if sens > 0 else "plus petit = deconfondre",
                "seuil": round(sens * seuil, 3),
                "bonnes_decisions_cv": round(float(np.mean(bonnes)), 2) if bonnes else np.nan})
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--racine", default="data/etape2")
    parser.add_argument("--resultats", default="results/etape2/resultats_avec_gains.csv")
    parser.add_argument("--sortie", default="results/etape2/diagnostics")
    args = parser.parse_args()
    sortie = Path(args.sortie)
    sortie.mkdir(parents=True, exist_ok=True)

    r = pd.read_csv(args.resultats, low_memory=False)
    r["u"] = r["u"].fillna("-")
    r["variante"] = r["variante"].fillna("-")
    f1 = r.groupby(["jeu", "methode", "variante", "u"])["skel_f1"].mean()

    lignes = []
    for jeu, infos in r.groupby("jeu"):
        premiere = infos.iloc[0]
        pc = f1.get((jeu, "pc_seul", "-", "-"), np.nan)
        ligne = {
            "jeu": jeu,
            "source_dataset": premiere["source_dataset"],
            "confounding": premiere.get("confounding", "linear"),
            "fanout": premiere["fanout"],
            "f1_pc": pc,
            "gain_ivae": f1.get((jeu, "residus_nl", "ivae", "env"), np.nan) - pc,
            "gain_vae": f1.get((jeu, "residus_nl", "vae", "aucun"), np.nan) - pc,
            "gain_lrps": f1.get((jeu, "lrps_pc", "-", "-"), np.nan) - pc,
            "rang_lrps": infos.loc[infos["methode"] == "lrps_pc", "lrps_rang"].mean(),
            "r2_latents_vae": infos.loc[(infos["methode"] == "residus_nl") & (infos["variante"] == "vae"),
                                        "r2_latents"].mean() if "r2_latents" in infos else np.nan,
        }
        ligne.update(diagnostics_donnees(Path(args.racine) / jeu))
        ligne["densite_pc"] = infos.loc[infos["methode"] == "pc_seul", "n_pred_edges"].mean() / ligne.pop("p")
        lignes.append(ligne)
    tableau = pd.DataFrame(lignes)
    tableau.to_csv(sortie / "diagnostics_par_jeu.csv", index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("=== Gains moyens selon la densite de confusion ===")
    print(tableau.groupby(["confounding", "fanout"])[["f1_pc", "gain_ivae", "gain_vae", "gain_lrps"]
                                                    + DIAGNOSTICS].mean().round(2), "\n")

    evaluation = pd.DataFrame([evaluer(tableau, d, c) for c in ["gain_ivae", "gain_lrps"] for d in DIAGNOSTICS])
    evaluation.to_csv(sortie / "evaluation_diagnostics.csv", index=False)
    print("=== Les diagnostics predisent-ils le signe du gain ? ===")
    print(evaluation.to_string(index=False))


if __name__ == "__main__":
    main()
