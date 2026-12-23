"""Controles ajoutes a E18 (hors config de depart).

  population  erreur exacte (sans echantillonnage) de la regle calibree selon ce qu'on cache a l'encodeur
  placebo     PC complet : cacher les voisins, ou AUTANT de variables non voisines tirees au hasard
  reference   l'ecart restant au vrai H vient-il du posterieur, estime sur 15 000 lignes seulement ?

    python docs/backlog/E18/controles/controles_e18.py population placebo reference --workers 6

Utilise le vrai graphe X-X : instrument de diagnostic, pas une methode."""
import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np
import pandas as pd
from cei_ivae.proxy import signed_study as S
from cei_ivae.proxy.coupling import BlockProvider, linear_posterior, withheld_sets
from cei_ivae.proxy.generator import ProxyDataConfig, make_dataset, reference_rows
from cei_ivae.proxy.linear_world import linear_world
from cei_ivae.synthetic.graphs import topological_order

PAIRES = list(itertools.combinations(range(30), 2))
ICI = Path(__file__).resolve().parent


def ensemble_au_hasard(vois, d, rng):
    """La paire et autant de variables non voisines qu'elle a de voisins (None si c'est impossible)."""
    paire, vois = vois
    autres, m = np.setdiff1d(np.arange(d), sorted(vois)), len(vois) - 2
    return None if m > len(autres) else {*paire, *(int(v) for v in rng.choice(autres, m, replace=False))}


# ---------------------------------------------------------------- population
def rho_calibre(C, d, i, j, S_, caches):
    """Correlation partielle exacte de (i, j) sachant le proxy calibre et X_S. NaN si l'encodeur ne voit plus aucun
    enfant d'un confondeur : la regle calibree n'est alors pas definie."""
    h, vis = list(range(d, len(C))), [v for v in range(d) if v not in caches]
    B = np.linalg.solve(C[np.ix_(vis, vis)], C[np.ix_(vis, h)])
    M, V, y = C[np.ix_(h, vis)] @ B, C[np.ix_(h, h)], [i, j, *S_]
    K = C[np.ix_(y, vis)] @ B
    if np.linalg.eigvalsh(M).min() < 1e-6:
        return np.nan, np.nan
    m = [a for a, v in enumerate(y) if v in caches]
    K[m] = K[m] @ np.linalg.solve(M, V)
    w, Q = np.linalg.eigh(np.block([[C[np.ix_(y, y)], K], [K.T, V]]))
    P = np.linalg.pinv((Q * np.maximum(w, 1e-8)) @ Q.T)
    return abs(P[0, 1] / np.sqrt(P[0, 0] * P[1, 1])), float(np.mean(np.diag(M) / np.diag(V)))


def tache_population(a):
    """Paires non adjacentes ayant au moins un voisin, S = parents X-X du dernier : la vraie valeur est 0. Les trois
    conditions sont comparees sur les memes paires ; ``impossible`` compte celles ou l'une n'est pas calculable."""
    c, deg, s = a
    W = linear_world(children=c, degree=deg, seed=5000 + s)
    d, adj, rng = W.d, (W.dag + W.dag.T) > 0, np.random.default_rng(s)
    rang, partage = {v: k for k, v in enumerate(topological_order(W.dag))}, (W.children.T @ W.children) > 0
    L = []
    for p in itertools.combinations(range(d), 2):
        if adj[p]:
            continue
        i, j = p if rang[p[0]] < rang[p[1]] else p[::-1]
        vois = {i, j, *(int(v) for v in np.flatnonzero(adj[i] | adj[j]))}
        if len(vois) == 2:
            continue
        S_, classe = list(np.flatnonzero(W.dag[:, j])), "C" if partage[p] else "O"
        cas = {"paire": {i, j}, "voisins": vois, "hasard": ensemble_au_hasard((p, vois), d, rng)}
        res = {n: (np.nan, np.nan) if k is None else rho_calibre(W.cov, d, i, j, S_, k) for n, k in cas.items()}
        ok = all(np.isfinite(e) for e, _ in res.values())
        for n, (e, r2) in res.items():
            L.append({"c": c, "degre": deg, "graine": s, "classe": classe, "cache": n, "erreur": e if ok else np.nan,
                      "r2": r2 if ok else np.nan, "impossible": float(not ok)})
    return L


# ---------------------------------------------------------------- echantillon fini
def monde(deg, s, n):
    cfg = ProxyDataConfig(n_samples=n, n_eval=5000, n_observed=30, n_hidden=3, hidden_children=10, mechanism="linear",
                          n_envs=10, env_strength="medium", modulation="variance", u_role="A", expected_degree=deg)
    ds = make_dataset(cfg, s)
    return ds, reference_rows(cfg, s), ds.U[:, 1:].astype(float)


def ligne(ds, ctx, bp, correction, **kw):
    adj, _, _ = S.run_pc(ds.X, bp, ctx, correction=correction)
    r = {**kw, **{k: float(v) for k, v in S._scores(ds.truth, adj).items() if np.isscalar(v)}}
    if bp is not None:
        banque = S.oracle_bank(ds.truth)
        dep = S._decide(S.CITester(ds.X, bp, extra=ctx, correction=correction), banque, 0.01)
        r["rejets_nuls"] = float(dep[(banque.cls != "T").to_numpy()].mean())
    return {**r, "faux_liens": r["C_linked"] + r["O_linked"]}


def vrai_h(ds):
    return BlockProvider(30, {(): ds.H}, {p: () for p in PAIRES})


def tache_placebo(a):
    deg, s = a
    ds, ref, ctx = monde(deg, s, 20000)
    vois, rng = withheld_sets(ds.truth.D, "lpo_neighbours"), np.random.default_rng([s, 99])
    hasard = {p: tuple(sorted(ensemble_au_hasard((p, set(k)), 30, rng))) for p, k in vois.items()}
    L = [ligne(ds, ctx, None, "none", degre=deg, graine=s, cache="sans proxy"),
         ligne(ds, ctx, vrai_h(ds), "none", degre=deg, graine=s, cache="vrai H")]
    for nom, w in (("paire", None), ("hasard", hasard), ("voisins", vois)):
        bp = linear_posterior(ds.X, *ref, encoder="lpo_exact", withheld=w)
        L.append(ligne(ds, ctx, bp, "posterior", degre=deg, graine=s, cache=nom))
    return L


def tache_reference(a):
    deg, s = a
    ds, (Xr, Hr), ctx = monde(deg, s, 200000)
    w = withheld_sets(ds.truth.D, "lpo_component")
    L = [ligne(ds, ctx, vrai_h(ds), "none", degre=deg, graine=s, posterieur="vrai H")]
    for n in (15000, 195000):
        bp = linear_posterior(ds.X, Xr[:n], Hr[:n], encoder="lpo_exact", withheld=w)
        L.append(ligne(ds, ctx, bp, "posterior", degre=deg, graine=s, posterieur=f"composantes cachees, {n} lignes"))
    return L


ETUDES = {
    "population": (tache_population, list(itertools.product((4, 10, 18), (1, 2, 3), range(12))), ["c", "degre", "classe", "cache"]),
    "placebo": (tache_placebo, list(itertools.product((1.0, 2.0), range(5000, 5010))), ["degre", "cache"]),
    "reference": (tache_reference, list(itertools.product((0.5, 1.0), range(5100, 5112))), ["degre", "posterieur"])}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("etudes", nargs="+", choices=list(ETUDES))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sortie", type=Path, default=ICI)
    a = ap.parse_args()
    for nom in a.etudes:
        tache, travaux, cles = ETUDES[nom]
        with ProcessPoolExecutor(a.workers) as pool:
            D = pd.DataFrame([r for L in pool.map(tache, travaux) for r in L])
        M = D.groupby([*cles, "graine"]).mean(numeric_only=True).reset_index()     # l'unite est le monde
        M.to_csv(a.sortie / f"{nom}_mondes.csv", index=False, float_format="%.5g")
        T = M.drop(columns="graine").groupby(cles).mean().reset_index()
        T.to_csv(a.sortie / f"{nom}.csv", index=False, float_format="%.5g")
        print(f"\n## {nom}\n{T.round(3).to_string(index=False)}")
