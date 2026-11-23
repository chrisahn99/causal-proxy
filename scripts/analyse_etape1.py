"""Analyse de l'etape 1 a partir de results/etape1/resultats_avec_gains.csv.

Principe : on moyenne d'abord les graines (une valeur par jeu, methode, u, variante),
puis on compare les methodes jeu par jeu (comparaisons appariees), condition par condition.
Une condition = famille de graphe (G02, 10 variables ; ER, 30 variables) x densite de
confusion x mecanisme. Tests de Wilcoxon apparies sur les jeux de la condition.

Ecrit des tableaux CSV dans results/etape1/analyse/ et les affiche.

Usage :
  python scripts/analyse_etape1.py --entree results/etape1/resultats_avec_gains.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REFERENCES = ["pc_seul", "pc_avec_u", "fci", "fci_avec_u", "lrps_pc", "lrps_ges", "oracle", "oracle_residus"]


def preparer(chemin):
    d = pd.read_csv(chemin, low_memory=False)
    d = d[d["methode"] != "ges_seul"].copy()
    d["famille"] = np.where(d["source_dataset"].str.startswith("ER"), "ER_p30", "G02_p10")
    d["densite"] = np.where(d["fanout"] <= 3, "parcimonieuse", "dense")
    d["u"] = d["u"].fillna("-")
    d["variante"] = d["variante"].fillna("-")
    d["nom"] = np.where(d["variante"] == "-", d["methode"], d["methode"] + "[" + d["variante"] + "]")
    cles = ["famille", "densite", "mechanism", "regime", "n_envs", "jeu", "nom", "u"]
    mesures = ["skel_f1", "skel_precision", "skel_recall", "spurious_found",
               "n_confounded_pairs", "mcc_conf", "lrps_rang"]
    return d.groupby(cles, as_index=False)[mesures].mean()


def wilcoxon_p(x):
    x = np.asarray(x)
    x = x[~np.isnan(x)]
    if len(x) < 5 or np.allclose(x, 0):
        return np.nan
    return wilcoxon(x).pvalue


def comparer(m, methode, reference, u_methode="env", u_reference="-"):
    """Gain de F1 apparie (methode - reference) par condition."""
    cond = ["famille", "densite", "mechanism"]
    a = m[(m["nom"] == methode) & (m["u"].isin([u_methode, "-"]))]
    b = m[(m["nom"] == reference) & (m["u"].isin([u_reference, "-", "env"]))]
    if reference in ("pc_avec_u", "fci_avec_u"):
        b = m[(m["nom"] == reference) & (m["u"] == u_reference)]
    j = a.merge(b, on=cond + ["regime", "n_envs", "jeu"], suffixes=("", "_ref"))
    j["gain"] = j["skel_f1"] - j["skel_f1_ref"]
    return j.groupby(cond).agg(
        gain_moyen=("gain", "mean"),
        part_jeux_gagnes=("gain", lambda g: (g > 0.005).mean()),
        p_wilcoxon=("gain", wilcoxon_p),
        n_jeux=("gain", "size"),
    ).round(3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--entree", default="results/etape1/resultats_avec_gains.csv")
    parser.add_argument("--sortie", default="results/etape1/analyse")
    args = parser.parse_args()
    sortie = Path(args.sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 300)
    pd.set_option("display.max_columns", 30)

    m = preparer(args.entree)
    cond = ["famille", "densite", "mechanism"]

    # 1. Tableau general : F1 moyen par methode (u = env pour les methodes avec u)
    vue = m[m["u"].isin(["-", "env", "aucun"])]
    t1 = vue.pivot_table(index="nom", columns=cond, values="skel_f1").round(2)
    t1.to_csv(sortie / "1_f1_par_methode.csv")
    print("=== 1. F1 du squelette par methode (u = env), moyenne sur regimes, n_envs et graines ===")
    print(t1, "\n")

    # 2. Liens parasites, paires cumulees
    s = vue.pivot_table(index="nom", columns=cond, values=["spurious_found", "n_confounded_pairs"], aggfunc="sum")
    t2 = (s["spurious_found"] / s["n_confounded_pairs"]).round(2)
    t2.to_csv(sortie / "2_liens_parasites.csv")
    print("=== 2. Taux de liens parasites (paires cumulees, plus bas = mieux) ===")
    print(t2, "\n")

    # 3. Meilleure variante iVAE contre les references, apparie par jeu
    lignes = []
    for methode in ["augmente[ivae]", "hybride[ivae]", "residus[ivae]",
                    "augmente[ivae_libres]", "hybride[ivae_libres]"]:
        for reference in ["pc_seul", "lrps_pc", "fci", "pc_avec_u", "augmente[vae]"]:
            ref_u = "env" if reference in ("pc_avec_u", "fci_avec_u") else "-"
            if reference == "augmente[vae]":
                ref_u = "aucun"
            c = comparer(m, methode, reference, "env", ref_u).reset_index()
            c.insert(0, "reference", reference)
            c.insert(0, "methode", methode)
            lignes.append(c)
    t3 = pd.concat(lignes, ignore_index=True)
    t3.to_csv(sortie / "3_ivae_contre_references.csv", index=False)
    print("=== 3. iVAE (u = env) contre les references : gain de F1 apparie par jeu ===")
    print(t3[t3["methode"].isin(["hybride[ivae]", "augmente[ivae]"])].to_string(index=False), "\n")

    # 4. Effet du regime et du nombre d'environnements (iVAE hybride, u = env, gain sur PC seul)
    a = m[(m["nom"] == "hybride[ivae]") & (m["u"] == "env")]
    b = m[m["nom"] == "pc_seul"][cond + ["regime", "n_envs", "jeu", "skel_f1"]]
    j = a.merge(b, on=cond + ["regime", "n_envs", "jeu"], suffixes=("", "_pc"))
    j["gain"] = j["skel_f1"] - j["skel_f1_pc"]
    t4 = j.pivot_table(index=["regime", "n_envs"], columns=cond, values="gain").round(3)
    t4.to_csv(sortie / "4_regime_nenvs.csv")
    print("=== 4. Gain de F1 sur PC seul selon le regime et n_envs (hybride[ivae], u = env) ===")
    print(t4, "\n")

    # 5. Effet du choix de u (iVAE hybride, regime meanvar), gain sur PC seul et MCC
    a = m[(m["nom"] == "hybride[ivae]") & (m["regime"] == "meanvar")]
    j = a.merge(b, on=cond + ["regime", "n_envs", "jeu"], suffixes=("", "_pc"))
    j["gain"] = j["skel_f1"] - j["skel_f1_pc"]
    t5 = j.pivot_table(index="u", columns=cond, values=["gain", "mcc_conf"]).round(3)
    t5.to_csv(sortie / "5_choix_de_u.csv")
    print("=== 5. Choix de u (hybride[ivae], regime meanvar) : gain de F1 sur PC seul et MCC ===")
    print(t5, "\n")

    # 6. Le choix de u compte-t-il ? Test apparie env contre x_proxy et random_group
    lignes = []
    for autre in ["x_proxy", "random_group", "env_coarse", "h_enfant"]:
        e = m[(m["nom"] == "hybride[ivae]") & (m["u"] == "env")]
        o = m[(m["nom"] == "hybride[ivae]") & (m["u"] == autre)]
        j = e.merge(o, on=cond + ["regime", "n_envs", "jeu"], suffixes=("", "_autre"))
        j["diff"] = j["skel_f1"] - j["skel_f1_autre"]
        r = j.groupby(cond + ["regime"]).agg(diff_f1=("diff", "mean"),
                                             p_wilcoxon=("diff", wilcoxon_p),
                                             n=("diff", "size")).round(3).reset_index()
        r.insert(0, "u_compare", autre)
        lignes.append(r)
    t6 = pd.concat(lignes, ignore_index=True)
    t6.to_csv(sortie / "6_env_contre_autres_u.csv", index=False)
    print("=== 6. F1(u = env) - F1(autre u), hybride[ivae] ===")
    print(t6[t6["regime"] == "meanvar"].to_string(index=False), "\n")

    # 7. LRpS : rang choisi selon la densite
    t7 = m[m["nom"] == "lrps_pc"].groupby(cond)["lrps_rang"].describe()[["mean", "min", "max"]].round(2)
    t7.to_csv(sortie / "7_rang_lrps.csv")
    print("=== 7. Rang choisi par LRpS (vrai nombre de confondeurs : 2) ===")
    print(t7)


if __name__ == "__main__":
    main()
