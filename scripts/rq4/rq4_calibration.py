"""
RQ4 sub-question 4.2: is the residual-confounding spectrum calibrated?

Worlds with a known number of *uncaptured* confounders (n_left): null worlds (q = 0), and confounded
worlds conditioned on the oracle with all, all-but-one, or none of the confounders, or on noisy oracles.
For each, four ways to call a spike: Marchenko-Pastur edge, column-permutation null, graph-aware
parametric null (learned sparse SEM), and the comparison with naive X.

    python scripts/rq4/rq4_calibration.py --workers 1 --seeds 2
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cei_ivae.proxy import CITester, ProxyDataConfig, ProxySpec, build_proxy, make_dataset, pc_always  # noqa
from cei_ivae.proxy.diagnostics import _spec  # noqa
from cei_ivae.proxy.rq4 import ggm_null, graph_null, residuals, spectrum_extra  # noqa


def one_world(args):
    cfg, seed = args
    import warnings
    warnings.filterwarnings("ignore")
    ds = make_dataset(cfg, seed)
    q = ds.q
    props = [("none", ProxySpec(kind="none"), q)]
    if q:
        props += [("oracle_k=q", ProxySpec(kind="oracle", k="q"), 0)]
        if q > 1:
            props += [("oracle_k=q-1", ProxySpec(kind="oracle", k="q-1"), 1)]
        props += [("oracle_k=q+1", ProxySpec(kind="oracle", k="q+1"), 0)]
        props += [(f"noisy_r2={r}", ProxySpec(kind="noisy_oracle", k="q", r2=r), np.nan) for r in (0.5, 0.9, 0.99)]
        props += [("pca_k=q", ProxySpec(kind="pca", k="q"), np.nan)]
    rows = []
    R0 = residuals(ds.X, None)
    for name, spec, n_left in props:
        prov = build_proxy(spec, ds.X, ds.U, ds.H, seed=0)
        R = residuals(ds.X, prov)
        res = pc_always(CITester(ds.X, prov, method="fisherz"), alpha=0.01, max_k=3, footprints=False)
        r = dict(cfg.to_dict(), data_seed=seed, proxy=name, n_left=n_left, k=prov.k,
                 **{f"spec_{k}": v for k, v in _spec(R).items()},
                 **{f"spec_{k}_naive": v for k, v in _spec(R0).items()},
                 **spectrum_extra(R), **graph_null(R, res.adj), **ggm_null(R, res.adj),
                 **{f"true_{k}": v for k, v in graph_null(R, ds.truth.dag.astype(int)).items()}, n_edges=int(np.triu((res.adj + res.adj.T) > 0, 1).sum()))
        if q:
            from cei_ivae.synthetic.evaluate import latent_scores
            r.update(span_r2=latent_scores(ds.truth, prov.get(())).get("span_r2", 0.0) if prov.k else 0.0)
            from cei_ivae.proxy.metrics import x_graph_metrics
            m = x_graph_metrics(ds.truth, res)
            r.update(spurious_confounded=m["spurious_confounded"], proj_f1=m["proj_f1"])
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--mechanisms", nargs="+", default=["linear"])
    ap.add_argument("--out", default="results/proxy/rq4_calibration")
    a = ap.parse_args()
    worlds = []
    rng = np.random.default_rng(42)
    for mech, d, deg, graph, n, s in itertools.product(a.mechanisms, [10, 20, 30], [1.0, 2.0, 3.0, 4.0], ["er", "sf"],
                                                      [1000, 5000, 20000], range(a.seeds)):
        worlds.append((ProxyDataConfig(n_samples=n, n_observed=d, n_hidden=0, hidden_children=0, expected_degree=deg,
                                       graph=graph, mechanism=mech), s))
        q = int(rng.choice([1, 2, 3]))
        c = int(rng.choice([x for x in (2, 4, 8, 15, 30) if x <= d]))
        worlds.append((ProxyDataConfig(n_samples=n, n_observed=d, n_hidden=q, hidden_children=c, expected_degree=deg,
                                       graph=graph, mechanism=mech, hidden_strength=float(rng.uniform(0.5, 2.0))), s))
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    if a.workers > 1:
        from multiprocessing import get_context
        with get_context("spawn").Pool(a.workers) as pool:
            for i, r in enumerate(pool.imap_unordered(one_world, worlds), 1):
                rows += r
                if i % 20 == 0:
                    print(f"{i}/{len(worlds)} {time.time()-t0:.0f}s", flush=True)
                    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    else:
        for i, w in enumerate(worlds, 1):
            rows += one_world(w)
            if i % 20 == 0:
                print(f"{i}/{len(worlds)} {time.time()-t0:.0f}s", flush=True)
                pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    print("done", len(rows))


if __name__ == "__main__":
    main()
