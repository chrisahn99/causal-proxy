"""RQ1 : trois directions de recherche testées sur le générateur de l'équipe.

1. Décodeur bien spécifié : iVAE linéaire dont le bruit d'observation a une précision creuse
   (graphical lasso) au lieu d'une variance diagonale. Si X = B X + W H + e, alors
   X = (I-B)^-1 W H + (I-B)^-1 e : le bruit n'est plus diagonal mais sa précision
   (I-B)^T Psi^-1 (I-B) est creuse. Ce modèle autorise donc les liens entre X.
   Hypothèse : la fuite disparaît et la correction redevient exacte avec des liens X-X.
2. Sensibilité à une variance a posteriori sous-estimée (cas probable d'un encodeur neuronal) :
   on multiplie la correction par c.
3. Mauvais choix du nombre de latents q_chapeau.
"""

import argparse
import itertools
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.covariance import graphical_lasso
from sklearn.decomposition import FactorAnalysis

from cei_ivae.proxy import ProxyDataConfig, ProxySpec, build_proxy, make_dataset
from rq1_correction_apprise import ivae_lineaire
from rq1_proxy_appris import mesures, pc_squelette, projeter_psd, r2_bloc


def glasso_precision(R, alpha):
    """Précision creuse estimée sur la matrice de covariance R (pénalité sur les corrélations)."""
    s = np.sqrt(np.clip(np.diag(R), 1e-6, None))
    C = R / np.outer(s, s)
    C = (C + C.T) / 2 + 1e-6 * np.eye(len(C))
    for ridge in [0.0, 1e-3, 1e-2, 5e-2]:
        try:
            _, Theta_c = graphical_lasso(C + ridge * np.eye(len(C)), alpha=alpha, max_iter=200, tol=1e-4)
            return Theta_c / np.outer(s, s)
        except FloatingPointError:
            continue
    return np.diag(1 / np.diag(R))


def ivae_lineaire_glasso(X, U, q, alpha, iterations=40, graine=0, W_init=None, retour_modele=False):
    """iVAE linéaire avec bruit d'observation à précision creuse.
    x = W z + e, e ~ N(0, Theta^-1), z | u ~ N(0, diag(lambda_u)). EM, M-step de Theta par glasso."""
    n, d = X.shape
    env = U.argmax(1) if U.ndim == 2 else U
    E = env.max() + 1
    fa = FactorAnalysis(n_components=q, random_state=graine).fit(X)
    W = fa.components_.T.copy() if W_init is None else W_init.copy()
    Theta = np.diag(1 / fa.noise_variance_)
    lam = np.ones((E, q))
    S = X.T @ X / n
    M = np.zeros((n, q))
    for _ in range(iterations):
        WtT = W.T @ Theta
        somme_Ezz = np.zeros((q, q))
        Ezz_diag = np.zeros((n, q))
        for e in range(E):
            ix = env == e
            P = np.linalg.inv(np.diag(1 / lam[e]) + WtT @ W)
            m = X[ix] @ (P @ WtT).T
            M[ix] = m
            somme_Ezz += ix.sum() * P + m.T @ m
            Ezz_diag[ix] = np.diag(P)[None, :] + m ** 2
        W = (X.T @ M) @ np.linalg.inv(somme_Ezz)
        R = S - W @ (M.T @ X / n)
        R = (R + R.T) / 2
        Theta = glasso_precision(R, alpha)
        for e in range(E):
            lam[e] = np.clip(Ezz_diag[env == e].mean(0), 1e-4, None)
        s = np.sqrt(lam.mean(0))
        W, lam = W * s, lam / s ** 2
    WtT = W.T @ Theta
    post_moy = np.zeros((q, q))
    for e in range(E):
        ix = env == e
        P = np.linalg.inv(np.diag(1 / lam[e]) + WtT @ W)
        M[ix] = X[ix] @ (P @ WtT).T
        post_moy += ix.mean() * P
    if retour_modele:
        return M, post_moy, dict(W=W, Theta=Theta, lam=lam, logvrais=log_vraisemblance(X, env, W, Theta, lam))
    return M, post_moy


def log_vraisemblance(X, env, W, Theta, lam):
    """Log-vraisemblance moyenne par ligne : x | e ~ N(0, W diag(lam_e) W^T + Theta^-1)."""
    Omega = np.linalg.inv(Theta)
    total = 0.0
    for e in range(lam.shape[0]):
        Xe = X[env == e]
        Sig = W @ np.diag(lam[e]) @ W.T + Omega
        _, logdet = np.linalg.slogdet(Sig)
        total -= 0.5 * (len(Xe) * logdet + np.einsum("ij,ij->", Xe @ np.linalg.inv(Sig), Xe))
    return total / len(X)


def init_contraste_u(X, U, q):
    """Directions de H estimées par contraste entre environnements.
    Cov(X | e) = W diag(lam_e) W^T + Omega : le bruit Omega (liens X-X compris) s'annule dans
    Cov(X | e) - moyenne_e Cov(X | e), qui est de rang q et d'image span(W)."""
    env = U.argmax(1) if U.ndim == 2 else U
    covs = [np.cov(X[env == e].T) for e in range(env.max() + 1)]
    moy = np.mean(covs, axis=0)
    A = sum((c - moy) @ (c - moy) for c in covs)
    val, vec = np.linalg.eigh(A)
    return vec[:, ::-1][:, :q] * np.sqrt(np.diag(moy).mean())


def une_tache(args):
    k, n, degre, graine, alpha_pc, alphas_glasso = args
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
        adj, _ = pc_squelette(C, d, n, list(range(d, d + Z.shape[1])), alpha_pc)
        lignes.append(dict(proxy=nom, k=k, n=n, degre=degre, graine=graine,
                           r2_h=r2_bloc(H, Z) if Z.shape[1] else 0.0,
                           **mesures(adj, adj_vrai, confondu), **extra))

    lancer("vrai_H", H)
    Zx = build_proxy(ProxySpec(kind="xproj", k="q"), X, U, H, seed=graine).get(())
    lancer("xproj_corrige", Zx, correction=np.cov((H - Zx).T))
    # direction 1 : décodeur à bruit structuré, initialisé par FA ou par contraste entre environnements
    Zi, post_i, _ = ivae_lineaire(Xc, U, q, graine=graine)
    lancer("ivae_lin", Zi)
    lancer("ivae_lin_corrige", Zi, correction=post_i)
    W_u = init_contraste_u(Xc, U, q)
    lancer("contraste_u", Xc @ W_u)
    for a in alphas_glasso:
        Zg, post_g, mg = ivae_lineaire_glasso(Xc, U, q, a, graine=graine, retour_modele=True)
        lancer(f"glasso_fa_{a}", Zg, logvrais=mg["logvrais"])
        lancer(f"glasso_fa_{a}_corrige", Zg, correction=post_g, logvrais=mg["logvrais"])
        Zu, post_u, mu = ivae_lineaire_glasso(Xc, U, q, a, graine=graine, W_init=W_u, retour_modele=True)
        lancer(f"glasso_u_{a}", Zu, logvrais=mu["logvrais"])
        lancer(f"glasso_u_{a}_corrige", Zu, correction=post_u, logvrais=mu["logvrais"])
    # direction 2 : variance a posteriori sous-estimée ou surestimée
    for c in [0.0, 0.25, 0.5, 0.75, 1.5]:
        lancer(f"ivae_lin_corrige_x{c}", Zi, correction=c * post_i, facteur=c)
    # direction 3 : nombre de latents mal choisi
    for q_ch in [2, 5]:
        Zq, post_q, _ = ivae_lineaire(Xc, U, q_ch, graine=graine)
        lancer(f"ivae_lin_q{q_ch}", Zq)
        lancer(f"ivae_lin_q{q_ch}_corrige", Zq, correction=post_q)
    return lignes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="+", default=[5, 15])
    ap.add_argument("--n", type=int, nargs="+", default=[1000, 5000, 20000])
    ap.add_argument("--degre", type=float, nargs="+", default=[0.0, 1.0, 2.0])
    ap.add_argument("--graines", type=int, default=6)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--glasso", type=float, nargs="+", default=[0.01, 0.05])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sortie", default="directions.csv")
    a = ap.parse_args()
    taches = [(k, n, deg, g, a.alpha, a.glasso)
              for k, n, deg, g in itertools.product(a.k, a.n, a.degre, range(a.graines))]
    lignes = []
    with Pool(a.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(une_tache, taches), 1):
            lignes += res
            print(f"[{i}/{len(taches)}]", flush=True)
            pd.DataFrame(lignes).to_csv(a.sortie, index=False)


if __name__ == "__main__":
    main()
