"""RQ1, sous-question 1.6 : FCI signale-t-il la confusion residuelle par une arete <-> ?

La pipeline ne garde que le squelette de FCI (une arete <-> y compte comme un lien) et un
nombre total d'aretes <->. Ce script relance FCI sur les memes mondes et les memes proxys
que results/proxy/rq1_fci (lus dans runs.csv) et classe chaque arete trouvee entre deux
variables observees :
  - paire confondue (sans lien direct)     : reliee par <-> (confusion signalee, bon)
                                              ou par une autre arete (faux lien causal)
  - vraie arete du graphe                  : marquee <-> a tort (fausse alerte) ou non
  - autre paire                            : faux lien quelconque

Une arete <-> se lit sur la PAG de causal-learn : G[i, j] = G[j, i] = 1.

Usage :
  python scripts/rq1_fci_bidirigees.py --runs results/proxy/rq1_fci/runs.csv
"""
import argparse
import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

from cei_ivae.proxy import ProxyDataConfig, ProxySpec, build_proxy, make_dataset
from cei_ivae.proxy.learners import _bk, _names

CLES_DONNEES = ["n_samples", "n_observed", "n_hidden", "hidden_children", "mechanism", "modulation", "u_role"]


def spec_depuis_ligne(ligne):
    """Reconstruit le ProxySpec a partir des colonnes de runs.csv."""
    if ligne["kind"] == "none":
        return ProxySpec(kind="none")
    if ligne["kind"] == "oracle":
        return ProxySpec(kind="oracle", k=ligne["k_requested"])
    if ligne["kind"] == "noisy_oracle":
        return ProxySpec(kind="noisy_oracle", r2=float(ligne["r2_target"]), k=ligne["k_requested"])
    raise ValueError(f"proxy non gere : {ligne['kind']}")


def fci_pag(X, Z, alpha, max_k):
    from causallearn.search.ConstraintBased.FCI import fci
    k, d = Z.shape[1], X.shape[1]
    zn, xn = _names(k, d)
    donnees = np.column_stack([Z, X]) if k else X
    with contextlib.redirect_stdout(io.StringIO()):
        G, _ = fci(donnees, "fisherz", float(alpha), depth=int(max_k), verbose=False, show_progress=False,
                   node_names=zn + xn, background_knowledge=_bk(zn, xn) if k else None)
    return G.graph[k:, k:]


def classer(E, truth):
    """Compte les aretes de la PAG E (entre X) selon le type de paire."""
    d = E.shape[0]
    iu = np.triu_indices(d, 1)
    adj = (E != 0) | (E.T != 0)
    bidir = (E == 1) & (E.T == 1)
    vraie = (np.asarray(truth.D) != 0) | (np.asarray(truth.D).T != 0)
    conf = np.asarray(truth.confounded) != 0
    a, b, v, c = adj[iu], bidir[iu], vraie[iu], conf[iu]
    autre = ~v & ~c
    n_conf = max(int(c.sum()), 1)
    return {
        "n_paires_confondues": int(c.sum()),
        "conf_reliees": float((a & c).sum() / n_conf),
        "conf_reliees_bidir": float((b & c).sum() / n_conf),
        "conf_reliees_autre": float((a & ~b & c).sum() / n_conf),
        "vraies_aretes_bidir": int((b & v).sum()),
        "vraies_aretes": int(v.sum()),
        "rappel": float((a & v).sum() / max(int(v.sum()), 1)),
        "autres_paires_reliees": int((a & autre).sum()),
        "autres_paires_bidir": int((b & autre).sum()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="results/proxy/rq1_fci/runs.csv")
    parser.add_argument("--max-k", type=int, default=3)
    parser.add_argument("--sortie", default=None)
    args = parser.parse_args()
    runs = pd.read_csv(args.runs)
    runs = runs[runs["learner"] == "fci_nodes"]
    sortie = Path(args.sortie) if args.sortie else Path(args.runs).with_name("fci_bidirigees.csv")

    lignes = []
    for _, ligne in runs.iterrows():
        donnees = {c: ligne[c] for c in CLES_DONNEES if c in ligne}
        for c in ("n_samples", "n_observed", "n_hidden", "hidden_children"):
            if c in donnees:
                donnees[c] = int(donnees[c])
        ds = make_dataset(ProxyDataConfig(**donnees), int(ligne["data_seed"]))
        prov = build_proxy(spec_depuis_ligne(ligne), ds.X, ds.U, ds.H, seed=int(ligne["model_seed"]))
        E = fci_pag(ds.X, prov.get(()), ligne["alpha"], args.max_k)
        lignes.append({"proxy": ligne["proxy"], "n_samples": donnees["n_samples"],
                       "data_seed": int(ligne["data_seed"]), **classer(E, ds.truth)})
        print(f"{ligne['proxy']:28s} N={donnees['n_samples']:5d} graine={int(ligne['data_seed'])}", flush=True)

    res = pd.DataFrame(lignes)
    res.to_csv(sortie, index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print(f"\necrit : {sortie}\n")
    print("Paires confondues : part reliee, dont par <-> (signalee) et par une autre arete (faux lien causal)")
    print(res.groupby(["proxy", "n_samples"])[["conf_reliees", "conf_reliees_bidir", "conf_reliees_autre",
                                               "vraies_aretes_bidir", "rappel", "autres_paires_reliees",
                                               "autres_paires_bidir"]].mean().round(2))


if __name__ == "__main__":
    main()
