"""Analyse de l'encodeur a bruit structure (protocole reglage / evaluation).

Usage :
    python scripts/rq1x2/analyse_struct.py results/proxy/rq1x2_struct_reglage results/proxy/rq1x2_struct_evaluation

Regle fixee avant l'evaluation : pour chaque famille (glasso_em, lrps), on garde le reglage qui maximise,
sur les graines de reglage, la moyenne de la F1 au degre 2 et de (1 - paires confondues reliees) au degre 0,
avec correction. On rapporte ensuite ce reglage sur les graines d'evaluation, avec un test de Wilcoxon
apparie contre PC naif, l'analyse factorielle corrigee et l'autre famille. Sorties dans <evaluation>/analyse/.
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

CELLULE = ["expected_degree", "hidden_children", "n_samples"]


def charger(dossier: str) -> pd.DataFrame:
    f = Path(dossier) / "runs.csv"
    d = pd.read_csv(f) if f.exists() else pd.concat(
        [pd.read_csv(p) for p in glob.glob(str(Path(dossier) / "parts" / "*.csv"))], ignore_index=True)
    d = d[~d["timeout"].astype(bool)].copy()
    d["methode"] = d["proxy"].str.replace("|k=q|insample", "", regex=False).str.replace("|k=q", "", regex=False)
    d["methode"] = d["methode"] + " / " + d["correction"]
    d["score"] = np.where(d["expected_degree"] > 0, d["proj_f1"], 1 - d["frac_confounded_pairs_linked"])
    return d


def choisir(reg: pd.DataFrame) -> dict:
    s = reg[reg["correction"] == "posterior"].groupby("methode")["score"].mean()
    choix = {}
    for fam in ("glasso_em", "lrps"):
        cand = s[s.index.str.contains(fam)]
        choix[fam] = cand.idxmax()
        print(f"reglage {fam} :")
        print(cand.sort_values(ascending=False).round(3).to_string(), "\n")
    return choix


def comparer(ev: pd.DataFrame, a: str, b: str, metrique: str, masque) -> str:
    s = ev[masque]
    A = s[s["methode"] == a].set_index(CELLULE + ["data_seed"])[metrique]
    B = s[s["methode"] == b].set_index(CELLULE + ["data_seed"])[metrique]
    x = (A - B).dropna()
    if len(x) == 0 or (x == 0).all():
        return f"{a} = {b}"
    return f"{a} {A.mean():.3f} contre {b} {B.mean():.3f} (n = {len(x)}, p = {wilcoxon(x).pvalue:.1e})"


def main() -> None:
    reg, ev = charger(sys.argv[1]), charger(sys.argv[2])
    choix = choisir(reg)
    garder = ["none / none", "oracle / none", "fa / posterior", "struct|oracle / posterior",
              choix["glasso_em"], choix["lrps"]]
    sortie = Path(sys.argv[2]) / "analyse"
    sortie.mkdir(exist_ok=True)
    e = ev[ev["methode"].isin(garder)]
    lignes = []
    for met in ("proj_f1", "frac_confounded_pairs_linked", "spurious_other", "proj_recall"):
        t = e.pivot_table(index="methode", columns=CELLULE, values=met).reindex(garder)
        lignes.append(f"=== {met} (evaluation, graines {ev.data_seed.min()}-{ev.data_seed.max()}) ===\n"
                      + t.round(3).to_string() + "\n")
    deg2 = ev["expected_degree"] > 0
    lignes.append("=== tests apparies (F1, degre 2) ===")
    for b in ("none / none", "fa / posterior", choix["lrps"]):
        lignes.append(comparer(ev, choix["glasso_em"], b, "proj_f1", deg2))
    lignes.append(comparer(ev, choix["lrps"], "none / none", "proj_f1", deg2))
    for c in sorted(ev["hidden_children"].unique()):
        m = deg2 & (ev["hidden_children"] == c)
        lignes.append(f"c = {c} : " + comparer(ev, choix["glasso_em"], "none / none", "proj_f1", m)
                      + " | " + comparer(ev, choix["lrps"], "none / none", "proj_f1", m))
    texte = "\n".join(lignes)
    (sortie / "resultats_struct.txt").write_text(texte)
    e.groupby(["methode"] + CELLULE)[["proj_f1", "frac_confounded_pairs_linked", "spurious_other",
                                       "proj_recall"]].mean().to_csv(sortie / "resume_struct.csv")
    pd.set_option("display.width", 250)
    print(texte)


if __name__ == "__main__":
    main()
