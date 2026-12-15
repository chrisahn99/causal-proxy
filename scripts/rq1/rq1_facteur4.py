"""RQ1 : d'où vient le facteur 4 entre la prédiction et l'observé ?

Hypothèse testée : la prédiction précédente ne regardait que 3 ensembles de conditionnement
(vide, parents, frères). PC en teste beaucoup plus, et il suffit d'UN test non significatif pour
retirer l'arête. La bonne prédiction est donc le minimum de la puissance sur TOUS les ensembles
que PC teste réellement.

Méthode, pour un oracle bruité (z = H + bruit, R2 fixé) :
  1. on lance PC sur l'échantillon (N lignes) en notant chaque ensemble S testé pour chaque paire ;
  2. on calcule pour chaque (paire, S) la corrélation partielle de population rho_S, à partir de la
     covariance d'un grand échantillon indépendant (N_pop = 200 000) du même monde ;
  3. prédiction ancienne : puissance au rho sur S = vide ; prédiction nouvelle : minimum de la
     puissance sur tous les S testés ; on compare au taux observé de paires confondues reliées.
"""
import argparse
import itertools
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import norm

from cei_ivae.proxy import ProxyDataConfig, make_dataset
from rq1_proxy_appris import corr_partielle


def puissance(rho, n, m, alpha):
    z = norm.ppf(1 - alpha / 2)
    mu = np.sqrt(max(n - m - 3, 1)) * abs(np.arctanh(np.clip(rho, -0.999999, 0.999999)))
    return norm.cdf(mu - z) + norm.cdf(-mu - z)


def pc_trace(C, d, n, bloc, alpha, max_k=3):
    """PC squelette ; renvoie l'adjacence et, pour chaque paire, la liste des S testés."""
    z_seuil = norm.ppf(1 - alpha / 2)
    adj = ~np.eye(d, dtype=bool)
    testes = {}
    for taille in range(max_k + 1):
        for a in range(d):
            for b in range(a + 1, d):
                if not adj[a, b]:
                    continue
                retire = False
                for vs in ([v for v in np.flatnonzero(adj[a]) if v != b],
                           [v for v in np.flatnonzero(adj[b]) if v != a]):
                    if len(vs) < taille:
                        continue
                    for S in itertools.combinations(vs, taille):
                        testes.setdefault((a, b), set()).add(tuple(sorted(S)))
                        cond = list(S) + bloc
                        r = corr_partielle(C, a, b, cond)
                        stat = np.sqrt(max(n - len(cond) - 3, 1)) * abs(np.arctanh(np.clip(r, -0.999999, 0.999999)))
                        if stat <= z_seuil:
                            adj[a, b] = adj[b, a] = False
                            retire = True
                            break
                    if retire:
                        break
    return adj, testes


def une_tache(args):
    k, n, r2, graine, alpha = args
    cfg = ProxyDataConfig(n_observed=30, n_hidden=3, hidden_children=k, n_samples=n + 200_000)
    ds = make_dataset(cfg, graine)
    X, H = ds.X, ds.H
    rng = np.random.default_rng(graine + 99)
    Z = H + rng.standard_normal(H.shape) * np.sqrt((1 / r2 - 1) * H.var(0))
    d, q = X.shape[1], H.shape[1]
    tout = np.column_stack([X, Z])
    C_ech = np.cov(tout[:n].T)            # l'échantillon vu par PC
    C_pop = np.cov(tout[n:].T)            # « population »
    bloc = list(range(d, d + q))
    adj, testes = pc_trace(C_ech, d, n, bloc, alpha)
    conf = np.asarray(ds.truth.confounded) != 0
    lignes = []
    for a, b in zip(*np.nonzero(np.triu(conf, 1))):
        a, b = int(a), int(b)
        S_testes = testes.get((a, b), {()})
        p_vide = puissance(corr_partielle(C_pop, a, b, bloc), n, q, alpha)
        p_tous = min(puissance(corr_partielle(C_pop, a, b, list(S) + bloc), n, len(S) + q, alpha) for S in S_testes)
        lignes.append(dict(k=k, n=n, r2=r2, graine=graine, relie=bool(adj[a, b]),
                           pred_vide=p_vide, pred_tous=p_tous, n_ensembles=len(S_testes)))
    return lignes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="+", default=[5, 15])
    ap.add_argument("--n", type=int, nargs="+", default=[1000, 5000, 20000])
    ap.add_argument("--r2", type=float, nargs="+", default=[0.9, 0.95])
    ap.add_argument("--graines", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sortie", default="facteur4.csv")
    a = ap.parse_args()
    taches = list(itertools.product(a.k, a.n, a.r2, range(a.graines), [a.alpha]))
    lignes = []
    with Pool(a.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(une_tache, taches), 1):
            lignes += res
            print(f"[{i}/{len(taches)}]", flush=True)
    df = pd.DataFrame(lignes)
    df.to_csv(a.sortie, index=False)
    r = df.groupby(["k", "r2", "n"])[["relie", "pred_vide", "pred_tous", "n_ensembles"]].mean().round(3)
    print(r.to_string())
    print("\nerreur absolue moyenne : vide", (r.relie - r.pred_vide).abs().mean().round(3),
          " tous", (r.relie - r.pred_tous).abs().mean().round(3))


if __name__ == "__main__":
    main()
