"""Analyse du balayage RQ1 x RQ2 (correction de covariance et leave-pair-out).

Usage :
    python scripts/rq1x2/analyse_rq1x2.py results/proxy/rq1x2_pilote [--figure]

Lit ``runs.csv`` (ou les ``parts/*.csv`` si runs.csv n'existe pas encore) et ecrit dans ``<dossier>/analyse/`` :
    resume.csv          moyennes par proxy, encodeur, correction, degre, c et N (unite = monde)
    tableau_n5000.txt   tableau lisible a N = 5 000 (paires confondues reliees, rappel, F1, autres liens)
    fig_confondues_vs_n.png   (avec --figure) paires confondues reliees en fonction de N
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

CLES = ["proxy_court", "correction", "expected_degree", "hidden_children", "n_samples"]
METRIQUES = ["frac_confounded_pairs_linked", "proj_recall", "proj_f1", "spurious_other", "span_r2"]


def charger(dossier: Path) -> pd.DataFrame:
    f = dossier / "runs.csv"
    if f.exists():
        d = pd.read_csv(f)
    else:
        d = pd.concat([pd.read_csv(p) for p in glob.glob(str(dossier / "parts" / "*.csv"))], ignore_index=True)
    d = d[~d["timeout"].astype(bool)]
    nom = d["kind"].astype(str)
    nom = np.where(d["kind"] == "noisy_oracle", "noisy_oracle_r2=" + d["r2_target"].astype(str), nom)
    enc = np.where(d["kind"].isin(["xproj", "pca", "fa", "vae", "ivae"]), "|" + d["encoder"].astype(str), "")
    d["proxy_court"] = pd.Series(nom, index=d.index) + pd.Series(enc, index=d.index)
    return d


def resume(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby(CLES)[METRIQUES]
    r = g.mean().add_suffix("")
    r["n_mondes"] = d.groupby(CLES)["data_seed"].nunique()
    sd = d.groupby(CLES)["frac_confounded_pairs_linked"].std()
    r["ic95_confondues"] = 1.96 * sd / np.sqrt(r["n_mondes"])
    return r.reset_index()


def tableau(r: pd.DataFrame, n: int) -> str:
    t = r[r.n_samples == n].pivot_table(index=["proxy_court", "correction"],
                                        columns=["expected_degree", "hidden_children"],
                                        values="frac_confounded_pairs_linked")
    f1 = r[r.n_samples == n].pivot_table(index=["proxy_court", "correction"],
                                         columns=["expected_degree", "hidden_children"], values="proj_f1")
    return ("=== part des paires confondues reliees, N = %d ===\n" % n + t.round(3).to_string()
            + "\n\n=== F1 du squelette (cible X-X), N = %d ===\n" % n + f1.round(3).to_string() + "\n")


def figure(r: pd.DataFrame, sortie: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lignes = [("oracle", "none", "vraie cause", "#14213D", "-"),
              ("noisy_oracle_r2=0.9", "none", "proxy bruite R2 = 0,9", "#8A93A3", "--"),
              ("fa|lpo_exact", "none", "AF, LPO, sans correction", "#C8641E", "-"),
              ("fa|lpo_exact", "naive", "AF, LPO, ancienne correction", "#C8641E", ":"),
              ("fa|lpo_exact", "posterior", "AF, LPO, correction recalee", "#2F6FDE", "-"),
              ("none", "none", "PC naif", "#B9B4A8", "-")]
    degres = sorted(r.expected_degree.unique())
    cs = sorted(r.hidden_children.unique())
    fig, axes = plt.subplots(len(degres), len(cs), figsize=(4 * len(cs), 3.2 * len(degres)), sharey=True,
                             squeeze=False)
    for i, deg in enumerate(degres):
        for j, c in enumerate(cs):
            ax = axes[i, j]
            for p, corr, lab, col, ls in lignes:
                s = r[(r.proxy_court == p) & (r.correction == corr) & (r.expected_degree == deg)
                      & (r.hidden_children == c)].sort_values("n_samples")
                if len(s):
                    ax.plot(s.n_samples, s.frac_confounded_pairs_linked, ls, color=col, lw=2, marker="o", ms=4,
                            label=lab)
            ax.set_xscale("log")
            ax.set_title(f"degre X-X {deg:g}, {c} enfants par cause", fontsize=10)
            ax.set_xlabel("N")
            if j == 0:
                ax.set_ylabel("paires confondues reliees")
            ax.grid(alpha=0.3)
    axes[0, -1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(sortie, dpi=150, bbox_inches="tight")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dossier")
    ap.add_argument("--figure", action="store_true")
    a = ap.parse_args()
    dossier = Path(a.dossier)
    sortie = dossier / "analyse"
    sortie.mkdir(exist_ok=True)
    d = charger(dossier)
    r = resume(d)
    r.to_csv(sortie / "resume.csv", index=False)
    texte = tableau(r, 5000)
    (sortie / "tableau_n5000.txt").write_text(texte)
    pd.set_option("display.width", 250)
    print(texte)
    if a.figure:
        figure(r, sortie / "fig_confondues_vs_n.png")


if __name__ == "__main__":
    main()
