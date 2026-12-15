"""RQ1 : la correction de covariance marche-t-elle avec un proxy APPRIS ? (générateur de l'équipe)

Données : cei_ivae.proxy.make_dataset (SCM linéaire, u = 10 environnements, rôle A, modulation
de la variance des confondeurs). On fait varier la densité du graphe entre X (expected_degree),
le nombre d'enfants par confondeur k et N.

Proxys, tous conditionnés dans chaque test de PC :
  vrai_H, aucun
  bruite, bruite_corrige      oracle bruité R2 = 0,9 ; correction Cov(z) - Sigma_eta (erreur classique)
  pca, xproj                  proxys de la pipeline (fonctions de X)
  xproj_corrige               xproj + correction Berkson avec la vraie covariance résiduelle
                              Cov(H - z) (utilise H : borne haute de ce qu'une correction peut faire)
  fa, fa_corrige              analyse factorielle = optimum d'un VAE linéaire à bruit diagonal ;
                              z = E[H | X] ; correction Cov(z) + Sigma_post (erreur de type Berkson)
  ivae_lin, ivae_lin_corrige  iVAE linéaire : même décodeur, a priori N(0, diag(lambda_u)) appris
                              par environnement (EM exact) ; z = E[H | X, u] ; même correction

Pourquoi la correction Berkson : pour une moyenne a posteriori, l'erreur H - z est non corrélée
à X, donc Cov(X, H) = Cov(X, z) et Cov(H) = Cov(z) + E[Cov(H | X)]. Si le modèle du décodeur
est juste, la covariance corrigée est exactement celle de (X, H) et PC se comporte comme l'oracle.

PC : rq1_proxy_appris.pc_squelette (squelette, |S| <= 3, Fisher), mêmes mesures que la pipeline.
"""
import argparse
import itertools
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis

from cei_ivae.proxy import ProxyDataConfig, ProxySpec, build_proxy, make_dataset
from rq1_proxy_appris import mesures, pc_squelette, projeter_psd, r2_bloc


def ivae_lineaire(X, U, q, iterations=100, graine=0):
    """iVAE linéaire gaussien : x = W z + e, e ~ N(0, diag(psi)), z | u ~ N(0, diag(lambda_u)).
    EM exact. Renvoie la moyenne a posteriori, la covariance a posteriori moyenne et lambda."""
    n, d = X.shape
    env = U.argmax(1) if U.ndim == 2 else U
    E = env.max() + 1
    fa = FactorAnalysis(n_components=q, random_state=graine).fit(X)
    W, psi = fa.components_.T.copy(), fa.noise_variance_.copy()
    lam = np.ones((E, q))
    S = X.T @ X / n
    for _ in range(iterations):
        WtPi = W.T / psi                                   # q x d
        M = np.zeros((n, q))
        somme_Ezz = np.zeros((q, q))
        Ezz_diag = np.zeros((n, q))
        for e in range(E):
            ix = env == e
            P = np.linalg.inv(np.diag(1 / lam[e]) + WtPi @ W)
            m = X[ix] @ (P @ WtPi).T
            M[ix] = m
            somme_Ezz += ix.sum() * P + m.T @ m
            Ezz_diag[ix] = np.diag(P)[None, :] + m ** 2
        W = (X.T @ M) @ np.linalg.inv(somme_Ezz)
        psi = np.clip(np.diag(S - W @ (M.T @ X / n)), 1e-4, None)
        for e in range(E):
            lam[e] = np.clip(Ezz_diag[env == e].mean(0), 1e-4, None)
        # échelle : les latents sont définis à un facteur près, on fixe la variance moyenne à 1
        s = np.sqrt(lam.mean(0))
        W, lam = W * s, lam / s ** 2
    WtPi = W.T / psi
    post_moy = np.zeros((q, q))
    for e in range(E):
        ix = env == e
        P = np.linalg.inv(np.diag(1 / lam[e]) + WtPi @ W)
        M[ix] = X[ix] @ (P @ WtPi).T
        post_moy += ix.mean() * P
    return M, post_moy, lam


def une_tache(args):
    k, n, degre, graine, r2, alpha = args
    cfg = ProxyDataConfig(n_observed=30, n_hidden=3, hidden_children=k, n_samples=n,
                          expected_degree=degre)
    ds = make_dataset(cfg, graine)
    X, U, H = ds.X, ds.U, ds.H
    d, q = X.shape[1], H.shape[1]
    Xc = X - X.mean(0)
    D = np.asarray(ds.truth.D) != 0
    adj_vrai = D | D.T
    confondu = np.asarray(ds.truth.confounded) != 0
    bloc = list(range(d, d + q))
    lignes = []

    def lancer(nom, Z, correction=None):
        C = np.cov(np.column_stack([Xc, Z]).T)
        if correction is not None:
            C[d:, d:] += correction
            C = projeter_psd(C)
        adj, _ = pc_squelette(C, d, n, bloc[:Z.shape[1]], alpha)
        lignes.append(dict(proxy=nom, k=k, n=n, degre=degre, graine=graine,
                           r2_h=r2_bloc(H, Z) if Z.shape[1] else 0.0,
                           **mesures(adj, adj_vrai, confondu)))

    lancer("vrai_H", H)
    lancer("aucun", np.zeros((n, 0)))
    rng = np.random.default_rng(graine + 777)
    var_eta = (1 / r2 - 1) * H.var(0)
    Zb = H + rng.standard_normal(H.shape) * np.sqrt(var_eta)
    lancer("bruite", Zb)
    lancer("bruite_corrige", Zb, correction=-np.diag(var_eta))
    lancer("pca", build_proxy(ProxySpec(kind="pca", k="q"), X, U, H, seed=graine).get(()))
    Zx = build_proxy(ProxySpec(kind="xproj", k="q"), X, U, H, seed=graine).get(())
    lancer("xproj", Zx)
    # xproj = meilleure fonction linéaire de X pour H, donc une vraie moyenne a posteriori :
    # sa correction Berkson avec la vraie covariance résiduelle est la borne haute (utilise H)
    lancer("xproj_corrige", Zx, correction=np.cov((H - Zx).T))
    fa = FactorAnalysis(n_components=q, random_state=graine).fit(Xc)
    W, psi = fa.components_.T, fa.noise_variance_
    post = np.linalg.inv(np.eye(q) + W.T @ (W / psi[:, None]))
    Zf = fa.transform(Xc)
    lancer("fa", Zf)
    lancer("fa_corrige", Zf, correction=post)
    Zi, post_i, _ = ivae_lineaire(Xc, U, q, graine=graine)
    lancer("ivae_lin", Zi)
    lancer("ivae_lin_corrige", Zi, correction=post_i)
    return lignes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="+", default=[5, 15])
    ap.add_argument("--n", type=int, nargs="+", default=[1000, 5000, 20000])
    ap.add_argument("--degre", type=float, nargs="+", default=[0.0, 1.0, 2.0])
    ap.add_argument("--graines", type=int, default=6)
    ap.add_argument("--r2", type=float, default=0.9)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sortie", default="correction_apprise.csv")
    a = ap.parse_args()
    taches = [(k, n, deg, g, a.r2, a.alpha)
              for k, n, deg, g in itertools.product(a.k, a.n, a.degre, range(a.graines))]
    lignes = []
    with Pool(a.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(une_tache, taches), 1):
            lignes += res
            print(f"[{i}/{len(taches)}]", flush=True)
            pd.DataFrame(lignes).to_csv(a.sortie, index=False)
    df = pd.DataFrame(lignes)
    pd.set_option("display.width", 250)
    for m in ["conf_relies", "faux_autres", "rappel", "r2_h"]:
        print(f"\n=== {m} ===")
        print(df.pivot_table(index="proxy", columns=["degre", "k", "n"], values=m).round(2).to_string())


if __name__ == "__main__":
    main()
