"""Analyse pré-enregistrée des résultats du protocole RQ1 (voir PROTOCOLE.md).

    python analyse_protocole.py principal.csv
    python analyse_protocole.py nonlineaire.csv --nonlineaire
Écrit les tableaux en CSV et un résumé texte dans le dossier analyse/.
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METHODE_PRINCIPALE = "structure_neuronal_cf_corrige"
BASELINES = ["pc_x", "pc_u", "fci_x", "lrps_pc", "lrps_ges", "ivae_neuronal", "ivae_neuronal_corrige"]
METRIQUES = ["proj_f1", "frac_confounded_pairs_linked", "spurious_other", "proj_shd", "n_est_edges"]
CLES = ["mecanisme", "role", "k", "degre", "n"]


def ic_bootstrap(x, b=2000, graine=0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(graine)
    moy = rng.choice(x, (b, len(x)), replace=True).mean(1)
    return float(np.quantile(moy, 0.025)), float(np.quantile(moy, 0.975))


def holm(p):
    p = np.asarray(p, float)
    ordre = np.argsort(p)
    m = len(p)
    ajuste = np.empty(m)
    courant = 0.0
    for rang, i in enumerate(ordre):
        courant = max(courant, min(1.0, (m - rang) * p[i]))
        ajuste[i] = courant
    return ajuste


def resume(df, cles):
    lignes = []
    for cle, g in df.groupby(cles + ["methode"]):
        ligne = dict(zip(cles + ["methode"], cle), n_graines=g.graine.nunique())
        for m in METRIQUES + [c for c in ["r2_h", "rejet_nul_confondu", "rejet_nul_autre"] if c in g]:
            bas, haut = ic_bootstrap(g[m])
            ligne.update({m: g[m].mean(), f"{m}_bas": bas, f"{m}_haut": haut})
        lignes.append(ligne)
    return pd.DataFrame(lignes)


def comparaisons(df):
    """Tests appariés (mêmes mondes) de la méthode principale contre chaque baseline, sur F1,
    configuration par configuration, cadres avec liens X-X seulement (sans lien, la F1 est
    dégénérée) ; correction de Holm sur l'ensemble des tests."""
    lignes = []
    for cle, g in df[df.degre > 0].groupby(CLES):
        piv = g.pivot_table(index="graine", columns="methode", values="proj_f1")
        if METHODE_PRINCIPALE not in piv:
            continue
        for b in BASELINES:
            if b not in piv:
                continue
            d = (piv[METHODE_PRINCIPALE] - piv[b]).dropna()
            p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
            lignes.append(dict(zip(CLES, cle), baseline=b, ecart_f1=d.mean(), p=p, n=len(d)))
    out = pd.DataFrame(lignes)
    out["p_holm"] = holm(out.p.values)
    out["verdict"] = np.where(out.p_holm < 0.05, np.where(out.ecart_f1 > 0, "mieux", "moins bien"), "pas de différence")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fichier")
    ap.add_argument("--nonlineaire", action="store_true")
    a = ap.parse_args()
    os.makedirs("analyse", exist_ok=True)
    df = pd.read_csv(a.fichier)
    pd.set_option("display.width", 250)
    if a.nonlineaire:
        r = resume(df, CLES + ["test"])
        r.to_csv("analyse/nonlineaire_resume.csv", index=False)
        print(r.pivot_table(index="methode", columns=["mecanisme", "test"],
                            values="frac_confounded_pairs_linked").round(3).to_string())
        print(r.pivot_table(index="methode", columns=["mecanisme", "test"], values="proj_f1").round(3).to_string())
        return
    r = resume(df, CLES)
    r.to_csv("analyse/principal_resume.csv", index=False)
    c = comparaisons(df)
    c.to_csv("analyse/principal_comparaisons.csv", index=False)
    with open("analyse/principal_resume.txt", "w") as f:
        for m in METRIQUES + ["rejet_nul_confondu", "rejet_nul_autre"]:
            if m in r:
                f.write(f"\n=== {m} (moyenne sur les graines) ===\n")
                f.write(r.pivot_table(index="methode", columns=["mecanisme", "role", "degre"], values=m)
                        .round(3).to_string() + "\n")
        f.write("\n=== méthode principale contre baselines (F1, Wilcoxon apparié, Holm) ===\n")
        f.write(c.groupby(["baseline", "verdict"]).size().unstack(fill_value=0).to_string() + "\n")
        f.write("\n=== écart de F1 moyen par baseline et cadre ===\n")
        f.write(c.pivot_table(index="baseline", columns=["mecanisme", "role"], values="ecart_f1").round(3).to_string() + "\n")
    print(open("analyse/principal_resume.txt").read())


if __name__ == "__main__":
    main()
