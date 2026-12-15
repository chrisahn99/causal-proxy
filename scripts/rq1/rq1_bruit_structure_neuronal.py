"""RQ1 : iVAE neuronal avec bruit d'observation structuré (liens entre X autorisés).

Principe en deux étapes :
1. Modèle linéaire à bruit structuré, initialisé par contraste entre environnements
   (rq1_directions.py) : on estime la précision creuse Theta du bruit d'observation,
   qui porte les liens entre X.
2. Blanchiment y = X L, avec Theta = L L^T. Si x = f(z) + e, e ~ N(0, Theta^-1), alors
   y = g(z) + e' avec e' ~ N(0, I) et g = L^T f : un iVAE standard (décodeur factorisé)
   est bien spécifié sur y. On entraîne donc l'iVAE de l'équipe sur (y, u).
Puis PC sur [X, z_chapeau] avec la correction par la variance a posteriori de l'encodeur.

Usage :
    python rq1_bruit_structure_neuronal.py --compter
    python rq1_bruit_structure_neuronal.py --tache 0 --dossier resultats_structure
    python rq1_bruit_structure_neuronal.py --fusionner --dossier resultats_structure
"""

import argparse
import glob
import itertools
import os

import numpy as np
import pandas as pd
import torch

from cei_ivae.proxy import ProxyDataConfig, make_dataset
from rq1_correction_ivae_neuronal import ivae_neuronal
from rq1_directions import init_contraste_u, ivae_lineaire_glasso
from rq1_proxy_appris import mesures, pc_squelette, projeter_psd, r2_bloc

K = [5, 15]
N = [1000, 5000, 20000]
DEGRES = [0.0, 1.0, 2.0]
ALPHA_GLASSO = 0.01


def liste_taches(graines, preset):
    return [(k, n, deg, g, preset) for k, n, deg, g in itertools.product(K, N, DEGRES, range(graines))]


def blanchir(Xc, U, q, graine):
    """Étape 1 : précision creuse du bruit estimée par le modèle linéaire initialisé par u."""
    W_u = init_contraste_u(Xc, U, q)
    Z_lin, post_lin, modele = ivae_lineaire_glasso(Xc, U, q, ALPHA_GLASSO, graine=graine,
                                                   W_init=W_u, retour_modele=True)
    Theta = (modele["Theta"] + modele["Theta"].T) / 2
    val, vec = np.linalg.eigh(Theta)
    Theta = vec @ np.diag(np.clip(val, 1e-6, None)) @ vec.T
    L = np.linalg.cholesky(Theta)
    Y = Xc @ L
    Y = Y / Y.std(0)
    return Y, Z_lin, post_lin


def une_tache(k, n, degre, graine, preset, alpha=0.01):
    torch.set_num_threads(1)
    cfg = ProxyDataConfig(n_observed=30, n_hidden=3, hidden_children=k, n_samples=n,
                          expected_degree=degre)
    ds = make_dataset(cfg, graine)
    X, U, H = ds.X, ds.U, ds.H
    d, q = X.shape[1], H.shape[1]
    Xc = X - X.mean(0)
    D = np.asarray(ds.truth.D) != 0
    adj_vrai = D | D.T
    confondu = np.asarray(ds.truth.confounded) != 0
    lignes = []

    def lancer(nom, Z, correction=None, **extra):
        C = np.cov(np.column_stack([Xc, Z]).T)
        if correction is not None:
            C[d:, d:] += correction
            C = projeter_psd(C)
        adj, _ = pc_squelette(C, d, n, list(range(d, d + Z.shape[1])), alpha)
        lignes.append(dict(proxy=nom, k=k, n=n, degre=degre, graine=graine,
                           r2_h=r2_bloc(H, Z) if Z.shape[1] else 0.0,
                           **mesures(adj, adj_vrai, confondu), **extra))

    lancer("vrai_H", H)
    Y, Z_lin, post_lin = blanchir(Xc, U, q, graine)
    lancer("lineaire_structure", Z_lin)
    lancer("lineaire_structure_corrige", Z_lin, correction=post_lin)
    # référence : iVAE neuronal sur X brut (même graine, mêmes réglages)
    Zn, post_n, perte_n = ivae_neuronal(X, U, q, graine, preset)
    lancer("ivae_neuronal", Zn, perte_val=perte_n)
    lancer("ivae_neuronal_corrige", Zn, correction=post_n, perte_val=perte_n)
    # iVAE neuronal sur les données blanchies
    Zs, post_s, perte_s = ivae_neuronal(Y, U, q, graine, preset)
    lancer("neuronal_structure", Zs, perte_val=perte_s)
    lancer("neuronal_structure_corrige", Zs, correction=post_s, perte_val=perte_s,
           var_post_moy=float(np.trace(post_s) / q), var_z_moy=float(Zs.var(0).mean()))
    return lignes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tache", type=int)
    ap.add_argument("--graines", type=int, default=10)
    ap.add_argument("--preset", default="base")
    ap.add_argument("--dossier", default="resultats_structure")
    ap.add_argument("--compter", action="store_true")
    ap.add_argument("--fusionner", action="store_true")
    a = ap.parse_args()
    taches = liste_taches(a.graines, a.preset)
    if a.compter:
        print(len(taches))
        return
    if a.fusionner:
        df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{a.dossier}/tache_*.csv"))])
        df.to_csv("bruit_structure_neuronal.csv", index=False)
        print(f"{df.graine.nunique()} graines, {len(df)} lignes")
        pd.set_option("display.width", 250)
        for m in ["conf_relies", "faux_autres", "rappel", "r2_h"]:
            print(f"\n=== {m} ===")
            print(df.pivot_table(index="proxy", columns=["degre", "k", "n"], values=m).round(2).to_string())
        return
    os.makedirs(a.dossier, exist_ok=True)
    lignes = une_tache(*taches[a.tache])
    pd.DataFrame(lignes).to_csv(f"{a.dossier}/tache_{a.tache:04d}.csv", index=False)


if __name__ == "__main__":
    main()
