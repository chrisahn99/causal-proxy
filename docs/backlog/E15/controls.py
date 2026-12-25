"""E15, checks added to the official sweep. They write to results/backlog/E15/controls (never read by the sweep).

    PYTHONPATH=src python docs/backlog/E15/controls.py --workers 8            # both parts below, resumes
    PYTHONPATH=src python docs/backlog/E15/controls.py --workers 8 --smoke    # one plumbing world (seed 2000), other folder

worlds  The 60 worlds of configs/backlog/E15_crossfit.yaml. The sweep reports graphs and leakage; this measures the bias itself,
        on one fixed valid test per pair (``oracle_bank``), and adds two yardsticks: the same encoder trained again from another
        seed (how much does an iVAE move for no reason?) and leave-pair-out (does the measure react when the input changes?).
pure    One confounder, c equal children, nothing else, PCA: the theory says -1/(c-1) for a full-input encoder.
"""
import argparse
import itertools
import os
import time
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

from cei_ivae.proxy.citests import CITester
from cei_ivae.proxy.encoders import ProxySpec, build_proxy
from cei_ivae.proxy.generator import make_dataset
from cei_ivae.proxy.linear_world import pure_child_world
from cei_ivae.proxy.metrics import leakage, proxy_metrics
from cei_ivae.proxy.queries import oracle_bank
from cei_ivae.proxy.signed_study import _scores, run_pc
from cei_ivae.proxy.sweep import expand_jobs, load_config
from cei_ivae.proxy.generator import ProxyDataConfig

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/backlog/E15_crossfit.yaml"
ALPHA = 0.01
# label -> (spec, model seed)
ARMS = {
    "none": (dict(kind="none"), 0),
    "true H": (dict(kind="oracle", k="q"), 0),
    "pca|full": (dict(kind="pca", k="q"), 0),
    "pca|crossfit": (dict(kind="pca", k="q", encoder="crossfit", folds=5), 0),
    "pca|lpo": (dict(kind="pca", k="q", encoder="lpo_exact"), 0),
    "ivae|full": (dict(kind="ivae", k="q"), 0),
    "ivae|crossfit": (dict(kind="ivae", k="q", encoder="crossfit", folds=5), 0),
    "ivae|full, seed 1": (dict(kind="ivae", k="q"), 1),
    "ivae|lpo": (dict(kind="ivae", k="q", encoder="lpo_blocks", blocks=5), 0),
}


def _r2_lin(Y, A):
    """Mean share of the variance of the columns of Y that a linear map of A explains."""
    A = np.column_stack([A, np.ones(len(A))])
    E = Y - A @ np.linalg.lstsq(A, Y, rcond=None)[0]
    return float(np.mean(1 - E.var(0) / Y.var(0)))


def world_job(a):
    data, seed, out = a
    path = Path(out) / f"c{data['hidden_children']}_s{seed}.csv.gz"
    if path.exists():
        return path.name, 0.0
    t0 = time.time()
    import torch
    torch.set_num_threads(1)
    ds = make_dataset(ProxyDataConfig(**data), seed)
    ctx, bank = ds.U[:, 1:].astype(float), oracle_bank(ds.truth)
    L = np.linalg.lstsq(np.column_stack([ds.H, np.ones(len(ds.H))]), ds.X, rcond=None)[0][:ds.q]   # total effect of each H
    i, j = bank.i.to_numpy(), bank.j.to_numpy()
    sign = np.sign((L[:, i] * L[:, j] * ds.truth.hidden_children[:, i] * ds.truth.hidden_children[:, j]).sum(0))
    rows, full = [], {}
    for name, (spec, ms) in ARMS.items():
        t1 = time.time()
        bp = build_proxy(ProxySpec(**spec), ds.X, ds.U, ds.H, seed=ms)
        adj, _, _ = run_pc(ds.X, bp, ctx, alpha=ALPHA)
        t = CITester(ds.X, bp, extra=ctx)
        rho = np.array([t.partial_corr(a, b, S) for a, b, S in zip(i, j, bank.S)])
        rej = np.array([t.test_pair(a, b, S) for a, b, S in zip(i, j, bank.S)]) <= ALPHA
        r = dict(c=data["hidden_children"], seed=seed, arm=name, **_scores(ds.truth, adj), seconds=time.time() - t1)
        for cl in "TCO":
            m = (bank.cls == cl).to_numpy()
            r.update({f"n_{cl}": int(m.sum()), f"abs_{cl}": np.abs(rho[m]).mean(), f"reject_{cl}": rej[m].mean()})
        m = (bank.cls == "C").to_numpy()
        r["signed_C"], r["negative_C"] = (rho * sign)[m].mean(), ((rho * sign)[m] < 0).mean()
        r.update(proxy_metrics(ds.truth, bp), **leakage(ds.truth, ds.X, bp, seed=ms))
        if name.endswith("|full"):
            full[spec["kind"]] = (bp.get(()), adj)
        if spec["kind"] in full:
            Z, A = full[spec["kind"]]
            if not bp.pair_dependent:
                r["same_block_r2"] = _r2_lin(Z, bp.get(()))
            r["edges_changed"] = int(np.triu(A != adj, 1).sum())
        rows.append(r)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path.name, time.time() - t0


def pure_job(a):
    c, n, seed, reps, out = a
    path = Path(out) / f"pure_c{c}_n{n}_s{seed}.csv.gz"
    if path.exists():
        return path.name, 0.0
    t0, W = time.time(), pure_child_world(c, seed)
    s = np.sign(W.M[c, :c])
    pairs = list(itertools.combinations(range(c), 2))
    rows = []
    for r in range(reps):
        X, H = W.sample(n, np.random.default_rng([seed, 2, r]))
        for enc in ("insample", "crossfit"):
            t = CITester(X, build_proxy(ProxySpec(kind="pca", k=1, encoder=enc, folds=5), X, np.zeros((n, 0), np.float32), H, seed=r))
            rows.append(dict(c=c, n=n, seed=seed, rep=r, encoder=enc,
                             signed=np.mean([t.partial_corr(i, j) * s[i] * s[j] for i, j in pairs]),
                             reject=np.mean([t.test_pair(i, j) <= ALPHA for i, j in pairs])))
    pd.DataFrame(rows).to_csv(path, index=False)
    return path.name, time.time() - t0


def _run(a):
    import warnings
    warnings.filterwarnings("ignore")
    return (world_job if len(a) == 3 else pure_job)(a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out = ROOT / ("results/backlog/E15_smoke/controls" if a.smoke else "results/backlog/E15/controls")
    out.mkdir(parents=True, exist_ok=True)
    worlds = {(j["data"]["hidden_children"], j["data_seed"]): j["data"] for j in expand_jobs(load_config(CONFIG))}
    if a.smoke:
        jobs = [(d, 2000, str(out)) for (c, s), d in worlds.items() if s == 0] + [(4, 300, 2000, 3, str(out))]
    else:
        jobs = [(d, s, str(out)) for (c, s), d in worlds.items()] + \
               [(c, n, s, 100, str(out)) for c in (4, 10, 18) for n in (300, 5000) for s in range(6)]
    with get_context("spawn").Pool(a.workers) as pool:
        for k, (name, sec) in enumerate(pool.imap_unordered(_run, jobs), 1):
            print(f"{time.strftime('%H:%M:%S')} [{k}/{len(jobs)}] {name} {sec:.0f}s", flush=True)
