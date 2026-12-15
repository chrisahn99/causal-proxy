"""RQ1 : la correction de covariance marche-t-elle avec un proxy APPRIS ?

Cadre (version légère, autonome, de la pipeline de l'équipe) :
  X = B X + Lambda H + E, linéaire gaussien, d variables observées, q causes cachées racines,
  chaque cause a k enfants observés, DAG aléatoire entre les X (degré moyen `degre`).

Proxys comparés (tous conditionnés dans chaque test de PC, comme pc_always) :
  vrai_H          le vrai H (référence oracle)
  aucun           pas de proxy
  bruite          oracle bruité z = H + eta, R2 fixé (mécanisme M1 seul)
  bruite_corrige  idem, covariance corrigée : Cov(z) - Sigma_eta
  fa              proxy appris : analyse factorielle (optimum d'un VAE linéaire à bruit diagonal),
                  z = moyenne a posteriori E[H | X]  (M1 + M2)
  fa_corrige      idem, covariance corrigée par la variance a posteriori : Cov(z) + Sigma_post
                  (erreur de type Berkson : l'erreur H - z est non corrélée à X, donc
                   Cov(X, H) = Cov(X, z) et Cov(H) = Cov(z) + Sigma_post)

PC : phase squelette, ensembles de taille <= max_k pris parmi les voisins courants,
test de Fisher sur la covariance jointe de [X, z].
"""
import argparse
import itertools
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.decomposition import FactorAnalysis


# ---------------------------------------------------------------- données
def generer(d, q, k, n, degre, graine, force=1.0):
    rng = np.random.default_rng(graine)
    ordre = rng.permutation(d)
    B = np.zeros((d, d))                       # B[j, i] : effet de X_i sur X_j
    p = degre / (d - 1)
    for a in range(d):
        for b in range(a + 1, d):
            if rng.random() < p:
                i, j = ordre[a], ordre[b]
                B[j, i] = rng.choice([-1, 1]) * rng.uniform(0.5, 1.0)
    L = np.zeros((d, q))
    for l in range(q):
        enfants = rng.choice(d, k, replace=False)
        L[enfants, l] = force * rng.choice([-1, 1], k) * rng.uniform(0.6, 1.0, k)
    var_bruit = rng.uniform(0.5, 1.0, d)
    A = np.linalg.inv(np.eye(d) - B)
    H = rng.standard_normal((n, q))
    E = rng.standard_normal((n, d)) * np.sqrt(var_bruit)
    X = (H @ L.T + E) @ A.T
    # population : covariance jointe de (X, H)
    Sxx = A @ (L @ L.T + np.diag(var_bruit)) @ A.T
    Sxh = A @ L
    adj = (B != 0) | (B.T != 0)
    enf = L != 0
    confondu = (enf.astype(int) @ enf.T.astype(int) > 0) & ~adj
    np.fill_diagonal(confondu, False)
    return X, H, adj, confondu, dict(Sxx=Sxx, Sxh=Sxh)


# ---------------------------------------------------------------- PC
def corr_partielle(C, a, b, cond):
    idx = [a, b, *cond]
    P = np.linalg.inv(C[np.ix_(idx, idx)])
    return -P[0, 1] / np.sqrt(P[0, 0] * P[1, 1])


def pc_squelette(C, d, n, bloc_z, alpha, max_k=3, garder_rho=False):
    """C : covariance (d + q) x (d + q), les q dernières lignes = proxy, toujours conditionné."""
    z_seuil = norm.ppf(1 - alpha / 2)
    adj = ~np.eye(d, dtype=bool)
    rho_min = {}
    for taille in range(max_k + 1):
        for a in range(d):
            for b in range(a + 1, d):
                if not adj[a, b]:
                    continue
                voisins = [v for v in np.flatnonzero(adj[a]) if v != b]
                voisins_b = [v for v in np.flatnonzero(adj[b]) if v != a]
                retire = False
                for vs in (voisins, voisins_b):
                    if len(vs) < taille:
                        continue
                    for S in itertools.combinations(vs, taille):
                        cond = list(S) + bloc_z
                        r = corr_partielle(C, a, b, cond)
                        if garder_rho:
                            rho_min[(a, b)] = min(rho_min.get((a, b), 1.0), abs(r))
                        stat = np.sqrt(max(n - len(cond) - 3, 1)) * abs(np.arctanh(np.clip(r, -0.999999, 0.999999)))
                        if stat <= z_seuil:
                            adj[a, b] = adj[b, a] = False
                            retire = True
                            break
                    if retire:
                        break
    return adj, rho_min


def projeter_psd(C):
    v, U = np.linalg.eigh((C + C.T) / 2)
    return (U * np.clip(v, 1e-6, None)) @ U.T


def mesures(adj_est, adj_vrai, confondu):
    iu = np.triu_indices(adj_vrai.shape[0], 1)
    e, v, c = adj_est[iu], adj_vrai[iu], confondu[iu]
    autre = ~v & ~c
    return dict(conf_relies=float((e & c).sum() / max(c.sum(), 1)),
                rappel=float((e & v).sum() / max(v.sum(), 1)),
                faux_autres=int((e & autre).sum()),
                n_conf=int(c.sum()))


# ---------------------------------------------------------------- une tâche
def une_tache(args):
    d, q, k, n, degre, graine, r2, alpha = args
    X, H, adj_vrai, confondu, pop = generer(d, q, k, n, degre, graine)
    rng = np.random.default_rng(graine + 777)
    Xc = X - X.mean(0)
    bloc = list(range(d, d + q))
    lignes = []

    def lancer(nom, Z, correction=None):
        C = np.cov(np.column_stack([Xc, Z]).T)
        if correction is not None:
            C[d:, d:] += correction
            C = projeter_psd(C)
        adj, _ = pc_squelette(C, d, n, bloc if Z.shape[1] else [], alpha)
        r2_h = r2_bloc(H, Z) if Z.shape[1] else 0.0
        lignes.append(dict(proxy=nom, d=d, q=q, k=k, n=n, degre=degre, graine=graine,
                           alpha=alpha, r2_h=r2_h, **mesures(adj, adj_vrai, confondu)))

    lancer("vrai_H", H)
    lancer("aucun", np.zeros((n, 0)))
    var_eta = (1 / r2 - 1)
    Zb = H + rng.standard_normal(H.shape) * np.sqrt(var_eta)
    lancer("bruite", Zb)
    lancer("bruite_corrige", Zb, correction=-var_eta * np.eye(q))
    fa = FactorAnalysis(n_components=q, random_state=graine).fit(Xc)
    W, psi = fa.components_.T, fa.noise_variance_
    post = np.linalg.inv(np.eye(q) + W.T @ (W / psi[:, None]))     # covariance a posteriori
    Zf = fa.transform(Xc)                                           # moyenne a posteriori
    lancer("fa", Zf)
    lancer("fa_corrige", Zf, correction=post)
    return lignes


def r2_bloc(H, Z):
    """Part moyenne de chaque H_l expliquée linéairement par le bloc Z."""
    Zc = np.column_stack([np.ones(len(Z)), Z])
    coef = np.linalg.lstsq(Zc, H, rcond=None)[0]
    res = H - Zc @ coef
    return float(np.mean(1 - res.var(0) / H.var(0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="+", default=[5, 15])
    ap.add_argument("--n", type=int, nargs="+", default=[1000, 5000, 20000])
    ap.add_argument("--degre", type=float, nargs="+", default=[0.0, 1.5])
    ap.add_argument("--graines", type=int, default=6)
    ap.add_argument("--r2", type=float, default=0.9)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sortie", default="proxy_appris.csv")
    a = ap.parse_args()
    taches = [(30, 3, k, n, deg, g, a.r2, a.alpha)
              for k, n, deg, g in itertools.product(a.k, a.n, a.degre, range(a.graines))]
    lignes = []
    with Pool(a.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(une_tache, taches), 1):
            lignes += res
            print(f"[{i}/{len(taches)}]", flush=True)
    df = pd.DataFrame(lignes)
    df.to_csv(a.sortie, index=False)
    pd.set_option("display.width", 220)
    for m in ["conf_relies", "faux_autres", "rappel", "r2_h"]:
        print(f"\n=== {m} ===")
        print(df.pivot_table(index="proxy", columns=["degre", "k", "n"], values=m).round(2))


if __name__ == "__main__":
    main()
