"""RQ1 : robustesse de la méthode (bruit structuré + correction) hors de ses hypothèses.

Deux axes :
- mécanismes entre variables : linear, additive, mlp (non linéaires) ;
- rôle de u : A (u ne touche que H), B (u touche H et X), D (u ne touche que X),
  E (u touche H mais de façon dégénérée).
L'initialisation par contraste entre environnements suppose que u ne touche que H (rôle A).

Usage local (proxys linéaires seulement) :
    python rq1_robustesse.py --local --workers 2
Usage Ruche (avec l'iVAE neuronal), une tâche par appel :
    python rq1_robustesse.py --compter
    python rq1_robustesse.py --tache 0 --dossier resultats_robustesse
    python rq1_robustesse.py --fusionner --dossier resultats_robustesse
"""

import argparse
import glob
import itertools
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from cei_ivae.proxy import ProxyDataConfig, ProxySpec, build_proxy, make_dataset
from rq1_bruit_structure_neuronal import blanchir
from rq1_correction_apprise import ivae_lineaire
from rq1_proxy_appris import mesures, pc_squelette, projeter_psd, r2_bloc

MECANISMES = ["linear", "additive", "mlp"]
ROLES = ["A", "B", "D", "E"]
K = [5, 15]
DEGRES = [1.0, 2.0]


def liste_taches(graines):
    return list(itertools.product(MECANISMES, ROLES, K, DEGRES, range(graines)))


def une_tache(mecanisme, role, k, degre, graine, neuronal=False, n=5000, alpha=0.01, preset="base"):
    cfg = ProxyDataConfig(n_observed=30, n_hidden=3, hidden_children=k, n_samples=n,
                          expected_degree=degre, mechanism=mecanisme, u_role=role)
    ds = make_dataset(cfg, graine)
    X, U, H = ds.X, ds.U, ds.H
    d, q = X.shape[1], H.shape[1]
    Xc = X - X.mean(0)
    D = np.asarray(ds.truth.D) != 0
    adj_vrai = D | D.T
    confondu = np.asarray(ds.truth.confounded) != 0
    lignes = []

    def lancer(nom, Z, correction=None):
        C = np.cov(np.column_stack([Xc, Z]).T)
        if correction is not None:
            C[d:, d:] += correction
            C = projeter_psd(C)
        adj, _ = pc_squelette(C, d, n, list(range(d, d + Z.shape[1])), alpha)
        lignes.append(dict(proxy=nom, mecanisme=mecanisme, role=role, k=k, n=n, degre=degre, graine=graine,
                           r2_h=r2_bloc(H, Z) if Z.shape[1] else 0.0,
                           **mesures(adj, adj_vrai, confondu)))

    lancer("vrai_H", H)
    lancer("aucun", np.zeros((n, 0)))
    Zx = build_proxy(ProxySpec(kind="xproj", k="q"), X, U, H, seed=graine).get(())
    lancer("xproj_corrige", Zx, correction=np.cov((H - Zx).T))
    Zi, post_i, _ = ivae_lineaire(Xc, U, q, graine=graine)
    lancer("ivae_lin", Zi)
    lancer("ivae_lin_corrige", Zi, correction=post_i)
    Y, Z_lin, post_lin = blanchir(Xc, U, q, graine)
    lancer("lineaire_structure", Z_lin)
    lancer("lineaire_structure_corrige", Z_lin, correction=post_lin)
    if neuronal:
        import torch

        from rq1_correction_ivae_neuronal import ivae_neuronal
        torch.set_num_threads(1)
        Zn, post_n, _ = ivae_neuronal(X, U, q, graine, preset)
        lancer("ivae_neuronal", Zn)
        lancer("ivae_neuronal_corrige", Zn, correction=post_n)
        Zs, post_s, _ = ivae_neuronal(Y, U, q, graine, preset)
        lancer("neuronal_structure", Zs)
        lancer("neuronal_structure_corrige", Zs, correction=post_s)
    return lignes


def _locale(args):
    return une_tache(*args, neuronal=False)


def resumer(df):
    pd.set_option("display.width", 250)
    for m in ["conf_relies", "faux_autres", "rappel", "r2_h"]:
        print(f"\n=== {m} ===")
        print(df.pivot_table(index="proxy", columns=["mecanisme", "role"], values=m).round(2).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tache", type=int)
    ap.add_argument("--graines", type=int, default=6)
    ap.add_argument("--dossier", default="resultats_robustesse")
    ap.add_argument("--compter", action="store_true")
    ap.add_argument("--fusionner", action="store_true")
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sortie", default="robustesse.csv")
    a = ap.parse_args()
    taches = liste_taches(a.graines)
    if a.compter:
        print(len(taches))
        return
    if a.local:
        lignes = []
        with Pool(a.workers) as pool:
            for i, res in enumerate(pool.imap_unordered(_locale, taches), 1):
                lignes += res
                print(f"[{i}/{len(taches)}]", flush=True)
                pd.DataFrame(lignes).to_csv(a.sortie, index=False)
        resumer(pd.DataFrame(lignes))
        return
    if a.fusionner:
        df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{a.dossier}/tache_*.csv"))])
        df.to_csv("robustesse_neuronal.csv", index=False)
        print(f"{len(df)} lignes")
        resumer(df)
        return
    os.makedirs(a.dossier, exist_ok=True)
    lignes = une_tache(*taches[a.tache], neuronal=True)
    pd.DataFrame(lignes).to_csv(f"{a.dossier}/tache_{a.tache:04d}.csv", index=False)


if __name__ == "__main__":
    main()
