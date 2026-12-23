"""E17, post hoc (designed after reading the result): do untouched encoders with equal scores err in the same direction?

    PYTHONPATH=src python docs/backlog/E17/directions.py --workers 8

Uses the proxies E17 trained (results/backlog/E17/natural/blocks), trains nothing. On the frozen oracle bank (one test per
pair) it compares, for every two encoders of a world, and for every encoder and its own mirror image:
  sign_corr     correlation over the 435 pairs of the signed term (1 = same direction, -1 = opposite; the mirror is -1)
  flips         share of the fixed tests whose decision differs (rule D1 of the 22 Dec study asks for more than 5 %)
  drho          mean absolute change of the partial correlation
  shared        R2 of one proxy given the other (1 = the same proxy up to a change of coordinates)
Writes directions_pairs.csv.gz (raw) and directions.csv.
"""
import argparse
import itertools
import os
from multiprocessing import get_context
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np
import pandas as pd

from cei_ivae.proxy import signed_study as S
from cei_ivae.proxy.signed_analysis import boot

ROOT, OUT = Path(__file__).resolve().parents[3], Path(__file__).parent
RAW = ROOT / "results/backlog/E17/natural"


def shared(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    return float(1 - (b - a @ np.linalg.lstsq(a, b, rcond=None)[0]).var(0).sum() / b.var(0).sum())


def world(args):
    job, cfg = args
    dcfg = S.ProxyDataConfig(**job["data"])
    ds = S.make_dataset(dcfg, job["seed"])
    ctx, X, H = ds.U[:, 1:].astype(float), ds.X, ds.H
    d, q, e, bank = X.shape[1], ds.q, ctx.shape[1], S.oracle_bank(ds.truth)
    cpl, enc = S.Coupler(X, H, ctx, seed=job["seed"]), []

    def measure(Z):
        k = Z.shape[1]
        C = np.cov(np.column_stack([X, H, Z, ctx]), rowvar=False)
        dec = [S.signed_decomposition(C, (i, j), range(d, d + q), range(d + q, d + q + k),
                                      list(s) + list(range(d + q + k, d + q + k + e)))
               for i, j, s in zip(bank.i, bank.j, bank.S)]
        bp = S.BlockProvider(d, {(): Z}, {p: () for p in itertools.combinations(range(d), 2)})
        return dict(Z=Z, signed=np.array([x["signed"][0, 1] for x in dec]), rho=np.array([x["rho_z"] for x in dec]),
                    dep=S._decide(S.CITester(X, bp, extra=ctx), bank, cfg["alpha"]))

    def compare(a, b):
        return dict(sign_corr=np.corrcoef(a["signed"], b["signed"])[0, 1], flips=(a["dep"] != b["dep"]).mean(),
                    drho=np.abs(a["rho"] - b["rho"]).mean(), shared=shared(a["Z"], b["Z"]))
    rows = []
    for p in cfg["proxies"]:
        for m in range(cfg["model_seeds"] if p["kind"] in S.NEURAL else 1):
            if p["kind"] in S.NEURAL:
                n0 = len(list((RAW / "blocks").iterdir()))
            Z = np.asarray(S.get_blocks(p, ds, dcfg, job["seed"], model_seed=m, cache=RAW / "blocks").get(()), float)
            if p["kind"] in S.NEURAL:
                assert len(list((RAW / "blocks").iterdir())) == n0, "a proxy was retrained"
            x = measure(Z)
            rows.append(dict(proxy_a=S.spec_label(p), seed_a=m, proxy_b="mirror", seed_b=m, **compare(x, measure(cpl(Z, -1.0)))))
            enc.append((S.spec_label(p), m, x))
    rows += [dict(proxy_a=a[0], seed_a=a[1], proxy_b=b[0], seed_b=b[1], **compare(a[2], b[2]))
             for a, b in itertools.combinations(enc, 2)]
    return pd.DataFrame(rows).assign(c=dcfg.hidden_children, seed=job["seed"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    cfg = S.load_study(ROOT / "configs/backlog/E17_natural_pairs.yaml")
    with get_context("spawn").Pool(ap.parse_args().workers) as pool:
        x = pd.concat(pool.map(world, [(j, cfg) for j in S.expand_study(cfg)], chunksize=1))
    from reading import pairs, tolerances
    key = ["c", "seed", "proxy_a", "seed_a", "proxy_b", "seed_b"]
    nat = pairs()
    y = x[x.proxy_b != "mirror"].merge(nat, on=key, validate="one_to_one")
    assert len(y) == len(nat)
    x.to_csv(OUT / "directions_pairs.csv.gz", index=False, float_format="%.5g")
    sets = {"own mirror image": x[x.proxy_b == "mirror"]}
    for tol, m in tolerances(y).items():
        sets[f"matched, {tol}" if tol != "all pairs" else tol] = y[m]
    rows = []
    for name, h in sets.items():
        for c, g in list(h.groupby("c")) + [("all", h)]:
            w = g.groupby(["c", "seed"])[["sign_corr", "flips", "drho", "shared"]].mean()
            f = boot(w.flips)
            rows.append(dict(comparison=name, c=c, n=len(g), worlds=len(w), flips=f["mean"], flips_lo=f["lo"], flips_hi=f["hi"],
                             **w[["drho", "sign_corr", "shared"]].mean(), sign_corr_min=g.sign_corr.min()))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "directions.csv", index=False, float_format="%.5g")
    print(t.round(3).to_string(index=False))
