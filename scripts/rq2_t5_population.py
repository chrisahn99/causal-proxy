#!/usr/bin/env python
"""RQ2 / T5: population (exact, no sampling) partial correlations in linear-Gaussian worlds.

World: H ~ N(0, I_q); X = W X + L H + e with W strictly lower triangular (ER DAG, expected degree 2),
each confounder has c children (loadings L), e ~ N(0, I). Everything is a linear map of the independent
vector G = [H, e, eta] (eta: the noise of the noisy oracle), so every covariance is exact.

For every pair (a, b), a < b in topological order, with S = Pa_X(b) minus a:
  * non-adjacent pairs: rho(Xa, Xb | X_S, H) = 0 exactly (local Markov). The value given a proxy block
    z instead of H is the residual that Fisher-z will eventually detect: a spurious edge. Split into
    confounded pairs (share a confounder: M1 + M2) and other pairs (collider opening: M2 only).
  * true edges: |rho(.. | z)| / |rho(.. | H)| < 1 means the proxy explains part of the edge away (M2).
The sample size at which Fisher-z (alpha = 0.01) detects a partial correlation rho is
  N*(rho) = (z_{alpha/2} / atanh|rho|)^2 + |S| + k + 3,
so a residual of a non-adjacent pair becomes a spurious edge for N > N*, and an attenuated true edge is
missed for N < N*.

Proxies: oracle H; noisy oracle (R^2 = r2); xproj = E[H | X] (best linear encoder) in-sample, leave-pair-
out and leave-neighbourhood-out; PCA (top q components of corr(X)) in-sample and leave-pair-out.
Also checks the conjecture of the research direction (Section 5.5):
  |rho(.|z) - rho(.|H)| = O(sqrt(eps) + delta_ab), eps = 1 - R^2(z | H), delta_ab = leakage of the pair.

    python scripts/rq2_t5_population.py --out results/proxy/rq2_t5_population
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

Z_CRIT = norm.ppf(1 - 0.01 / 2)


# ----------------------------------------------------------------------------------------------------
def make_world(d, q, c, rng, degree=2.0):
    W = np.zeros((d, d))                                   # W[i, j] = effect of X_j on X_i (j < i)
    p = degree / (d - 1)
    for i in range(1, d):
        for j in range(i):
            if rng.random() < p:
                W[i, j] = rng.choice([-1, 1]) * rng.uniform(0.3, 0.8)
    L = np.zeros((d, q))
    for h in range(q):
        ch = rng.choice(d, c, replace=False)
        L[ch, h] = rng.choice([-1, 1], c) * rng.uniform(0.5, 1.2, c)
    M = np.linalg.inv(np.eye(d) - W)
    # maps from G = [H (q), e (d), eta (q)] (all independent, unit variance)
    TX = np.hstack([M @ L, M, np.zeros((d, q))])
    TH = np.hstack([np.eye(q), np.zeros((q, d)), np.zeros((q, q))])
    TE = np.hstack([np.zeros((q, q)), np.zeros((q, d)), np.eye(q)])
    return dict(W=W, L=L, TX=TX, TH=TH, TE=TE, d=d, q=q)


def cov(A, B=None):
    return A @ (A if B is None else B).T                   # Sigma_G = I


def pcor(rows):
    """Partial correlation of rows[0], rows[1] given rows[2:] (each a linear map of G)."""
    R = np.vstack(rows)
    P = np.linalg.pinv(cov(R))
    r = -P[0, 1] / np.sqrt(max(P[0, 0] * P[1, 1], 1e-300))
    return float(np.clip(r, -0.999999, 0.999999))


def r2_of(target, given):
    """Mean over target rows of R^2(target_l | given) (population)."""
    if given.shape[0] == 0:
        return np.zeros(target.shape[0])
    Cgg = cov(given)
    Ctg = cov(target, given)
    expl = np.einsum("ij,jk,ik->i", Ctg, np.linalg.pinv(Cgg), Ctg)
    return expl / np.maximum(np.diag(cov(target)), 1e-12)


def xproj_map(w, keep):
    TXk = w["TX"][keep]
    beta = cov(w["TH"], TXk) @ np.linalg.pinv(cov(TXk))
    return beta @ TXk                                      # z = beta X_keep, as a map of G


def pca_map(w, keep, k):
    TXk = w["TX"][keep]
    C = cov(TXk)
    sd = np.sqrt(np.diag(C))
    R = C / np.outer(sd, sd)
    vals, V = np.linalg.eigh(R)
    V = V[:, ::-1][:, :k]
    return V.T @ (TXk / sd[:, None])


def neighbours(W):
    A = (W != 0) | (W != 0).T
    return [set(np.flatnonzero(A[j])) for j in range(len(W))]


# ----------------------------------------------------------------------------------------------------
def analyse_world(w, r2_noisy=(0.8, 0.95, 0.99)):
    d, q, W = w["d"], w["q"], w["W"]
    TX, TH = w["TX"], w["TH"]
    nb = neighbours(W)
    ch =[set(np.flatnonzero(w["L"][:, h])) for h in range(q)]
    allv = np.arange(d)
    cache = {}

    def block(name, a, b):
        if name == "oracle":
            return TH
        if name.startswith("noisy"):
            r2 = float(name.split("=")[1])
            return TH + np.sqrt(1 / r2 - 1) * w["TE"]
        kind, enc = name.split("|")
        if enc == "insample":
            excl = ()
        elif enc == "lpo":
            excl = (a, b)
        else:                                              # lno: pair + true neighbours
            excl = set((a, b)) | nb[a] | nb[b]
            if d - len(excl) < q + 2:
                excl = (a, b)
            excl = tuple(sorted(excl))
        key = (kind, excl)
        if key not in cache:
            keep = np.setdiff1d(allv, np.asarray(excl, int))
            cache[key] = xproj_map(w, keep) if kind == "xproj" else pca_map(w, keep, q)
        return cache[key]

    proxies = ["oracle"] + [f"noisy r2={r}" for r in r2_noisy] + \
              ["xproj|insample", "xproj|lpo", "xproj|lno", "pca|insample", "pca|lpo"]
    rows = []
    for a, b in itertools.combinations(range(d), 2):        # a < b: a is a non-descendant of b
        edge = W[b, a] != 0
        S = sorted(set(np.flatnonzero(W[b])) - {a})
        conf = any(a in c and b in c for c in ch)
        base = [TX[a], TX[b]] + [TX[s] for s in S]
        rho_h = pcor(base + list(TH))
        for name in proxies:
            Z = block(name, a, b)
            rho = pcor(base + list(Z))
            eps = float(np.mean(1 - r2_of(Z, TH)))
            delta = float(np.mean(r2_of(Z, np.vstack([TH, TX[[a, b]]])) - r2_of(Z, TH)))
            span = float(np.mean(r2_of(TH, Z)))
            nstar = (Z_CRIT / max(np.arctanh(abs(rho)), 1e-12)) ** 2 + len(S) + Z.shape[0] + 3
            rows.append(dict(a=a, b=b, edge=edge, confounded=conf, n_cond=len(S), proxy=name,
                             rho_h=rho_h, rho_z=rho, abs_dev=abs(rho - rho_h), eps=eps, delta=delta,
                             span_r2=span, n_star=nstar))
    return pd.DataFrame(rows)


def summarise(df):
    out = []
    Ns = (1000, 5000, 20000)
    for keys, g in df.groupby(["d", "c", "proxy"]):
        conf = g[~g.edge & g.confounded]
        oth = g[~g.edge & ~g.confounded]
        ed = g[g.edge]
        rec = dict(zip(["d", "c", "proxy"], keys))
        rec.update(span_r2=g.span_r2.mean(), leak_delta=g.delta.mean(),
                   rho_conf_median=conf.rho_z.abs().median() if len(conf) else np.nan,
                   rho_other_median=oth.rho_z.abs().median(),
                   edge_attenuation_median=(ed.rho_z.abs() / ed.rho_h.abs()).median())
        for N in Ns:
            rec[f"spur_conf_N{N}"] = (conf.n_star < N).mean() if len(conf) else np.nan
            rec[f"spur_other_N{N}"] = (oth.n_star < N).mean()
            rec[f"missed_N{N}"] = (ed.n_star > N).mean()
        out.append(rec)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/proxy/rq2_t5_population")
    ap.add_argument("--worlds", type=int, default=10, help="random worlds per (d, c)")
    ap.add_argument("--q", type=int, default=3)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    grid = [(30, c) for c in (2, 3, 5, 8, 12, 20, 30)] + [(60, c) for c in (2, 5, 12, 30, 60)]
    frames = []
    for d, c in grid:
        for s in range(args.worlds):
            rng = np.random.default_rng([d, c, s])
            df = analyse_world(make_world(d, args.q, c, rng))
            df["d"], df["c"], df["world"] = d, c, s
            frames.append(df)
        print(f"d={d} c={c} done", flush=True)
    pairs = pd.concat(frames, ignore_index=True)
    pairs.to_csv(out / "pairs.csv.gz", index=False)
    summ = summarise(pairs)
    summ.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    cols = ["d", "c", "proxy", "span_r2", "leak_delta", "rho_conf_median", "rho_other_median",
            "edge_attenuation_median", "spur_conf_N5000", "spur_other_N5000", "missed_N5000",
            "spur_conf_N20000"]
    print(summ[cols].round(3).to_string(index=False))

    # conjecture: |rho_z - rho_h| = O(sqrt(eps) + delta) for learned (x-dependent) proxies
    lr = pairs[pairs.proxy.str.contains(r"\|")]
    bound = np.sqrt(lr.eps.clip(lower=0)) + lr.delta.clip(lower=0)
    ratio = lr.abs_dev / bound.replace(0, np.nan)
    rho_s = spearmanr(lr.abs_dev, bound).correlation
    print(f"\nconjecture: Spearman(|drho|, sqrt(eps)+delta) = {rho_s:.3f}; "
          f"ratio |drho|/(sqrt(eps)+delta) quantiles 50/95/99/max = "
          f"{ratio.quantile(.5):.3f} / {ratio.quantile(.95):.3f} / {ratio.quantile(.99):.3f} / {ratio.max():.3f}")
    for p, g in lr.groupby("proxy"):
        b = np.sqrt(g.eps.clip(lower=0)) + g.delta.clip(lower=0)
        print(f"  {p:16s} Spearman {spearmanr(g.abs_dev, b).correlation:+.3f}  "
              f"max ratio {(g.abs_dev / b.replace(0, np.nan)).max():.3f}")


if __name__ == "__main__":
    main()
