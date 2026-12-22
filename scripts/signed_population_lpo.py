"""Why does the calibrated leave-pair-out correction fail with X-X edges? Exact population answer, no sampling.

For the exact linear posterior m = E[H | X_W] with the pair withheld, write B = Cov(Y, m) = A M + L (M = Var m,
V = Var H, L = Cov(E, m) the leak through the other variables). What each correction subtracts from Cov(Y):

    mean        B M^-1 B'               = A M A' + A L' + L A' + L M^-1 L'
    variance    B V^-1 B'                 (shrinks everything)
    calibrated  B M^-1 V M^-1 B'        = A V A' + A V M^-1 L' + L M^-1 V A' + L M^-1 V M^-1 L'

The calibrated version restores the confounding term A V A' exactly but multiplies the leak by V M^-1 >= 1. Here the
pairs lie in different components of the X-X graph, so with S = {} they are independent given H: any non-zero partial
correlation is an error. Withholding the whole components of the pair makes L = 0, which must bring the error to 0.

    python scripts/signed_population_lpo.py --out docs/signed_coupling/population_lpo.csv
"""
import argparse
import itertools

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

from cei_ivae.proxy.linear_world import linear_world


def rho_all(C, d, pair, keep):
    h = list(range(d, len(C)))
    B = np.linalg.solve(C[np.ix_(keep, keep)], C[np.ix_(keep, h)])
    cross, M, V = C[np.ix_(pair, keep)] @ B, C[np.ix_(h, keep)] @ B, C[np.ix_(h, h)]
    cal = np.linalg.solve(M, V)
    sub = dict(mean=cross @ np.linalg.solve(M, cross.T), variance=cross @ np.linalg.solve(V, cross.T),
               calibrated=cross @ cal @ np.linalg.solve(M, cross.T))
    R = {k: C[np.ix_(pair, pair)] - s for k, s in sub.items()}
    out = {k: abs(r[0, 1] / np.sqrt(r[0, 0] * r[1, 1])) if min(r[0, 0], r[1, 1]) > 0 else np.nan for k, r in R.items()}
    A = np.linalg.solve(V, C[np.ix_(h, pair)]).T
    out["leak"] = float(np.linalg.norm(cross - A @ M) / np.linalg.norm(cross))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worlds", type=int, default=40)
    ap.add_argument("--degrees", type=float, nargs="+", default=[0, 0.5, 1.0])
    ap.add_argument("--c", type=int, nargs="+", default=[10])
    ap.add_argument("--out", default="docs/signed_coupling/population_lpo.csv")
    a = ap.parse_args()
    rows = []
    for deg, c, s in itertools.product(a.degrees, a.c, range(a.worlds)):
        W = linear_world(children=c, degree=deg, seed=s)
        C, d = W.cov, W.d
        lab = connected_components(W.dag + W.dag.T)[1]
        share = (W.children.T @ W.children) > 0
        for i, j in itertools.combinations(range(d), 2):
            if lab[i] == lab[j]:
                continue
            for held, keep in (("pair", [v for v in range(d) if v not in (i, j)]),
                               ("components", [v for v in range(d) if lab[v] not in (lab[i], lab[j])])):
                if len(keep) < 6:
                    continue
                rows.append(dict(degree=deg, c=c, seed=s, cls="C" if share[i, j] else "O", withheld=held,
                                 neighbours=int((W.dag + W.dag.T)[[i, j]].sum()), **rho_all(C, d, [i, j], keep)))
    df = pd.DataFrame(rows)
    df["has_neighbours"] = df.neighbours > 0
    m = ["mean", "variance", "calibrated", "leak"]
    t = df.groupby(["c", "degree", "withheld", "cls", "has_neighbours", "seed"])[m].mean().groupby(
        level=[0, 1, 2, 3, 4]).mean().reset_index()
    t["pairs"] = df.groupby(["c", "degree", "withheld", "cls", "has_neighbours"]).size().to_numpy()
    from pathlib import Path
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out, index=False, float_format="%.5g")
    print(t.round(4).to_string(index=False))
