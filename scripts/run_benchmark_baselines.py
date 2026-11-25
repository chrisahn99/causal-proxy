#!/usr/bin/env python
"""Reference methods on benchmark datasets, scored against their truth (experiment A, and the
naive / oracle rows of experiment C).

For every dataset (CSV + sidecar written by ``prepare_benchmarks.py``), CI test and alpha:

* ``naive``  PC on the observed variables;
* ``oracle`` PC on [H, X] with tiers (only for masked datasets: H = the masked columns);
* ``fci``    FCI on X (``--fci``; Fisher-z only);
* ``naive_u`` / ``oracle_u``  the same with u as a context node (``--context env``; CD-NOD style).

Scores: every metric of :func:`cei_ivae.synthetic.evaluate.graph_scores` (``proj_*`` = latent projection,
the headline target; ``dag_*``; ``mag_*``; spurious edges on confounded pairs) plus, on unmasked datasets,
the CPDAG-aware orientation of :func:`cei_ivae.benchmarks.cpdag_scores`.

Writes ``<out>/runs.csv`` (one row per dataset x method x test x alpha) and ``<out>/summary.csv``
(means per benchmark, masking level, method, test, alpha). Already computed rows are kept (resumable).
``--workers N`` scores N datasets in parallel single-threaded processes.

Example
-------
    python scripts/run_benchmark_baselines.py --data data/processed/benchmarks/B01 \\
        data/processed/benchmarks/G01 data/processed/benchmarks/G04 --out results/benchmarks_marcos/expA
    python scripts/run_benchmark_baselines.py --data data/processed/benchmarks/G01 --tests rcit \\
        --alphas 0.01 --workers 4 --out results/benchmarks_marcos/expA
"""

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["name", "method", "indep_test", "alpha"]


def score_dataset(job):
    """All (method, test, alpha) rows of one dataset that are not in ``done``."""
    warnings.filterwarnings("ignore")
    from cei_ivae.benchmarks import cpdag_scores
    from cei_ivae.causal import CausalConfig, discover
    from cei_ivae.failure_modes.datasets import DatasetSpec, load_dataset
    from cei_ivae.failure_modes.strategies import resolve_max_k
    from cei_ivae.synthetic.evaluate import Truth, graph_scores, run_fci

    spec_d, tests, alphas, max_samples, with_fci, seed, done, context_col = job
    spec = DatasetSpec(**spec_d)
    ds = load_dataset(spec)
    ctx = None
    if context_col and context_col in ds.frame:
        ctx = pd.factorize(ds.frame[context_col].astype(str))[0].astype(float)
    truth = Truth(spec.ground_truth).align(ds.observed)
    npz = np.load(spec.ground_truth, allow_pickle=False)
    cfg_info = json.loads(str(npz["config"]))
    cp = None
    if "cpdag" in npz.files:
        order = [list(npz["observed_names"]).index(n) for n in ds.observed]
        cp = npz["cpdag"][np.ix_(order, order)]
    K, p = truth.H.shape[1], len(ds.observed)
    hn = [f"H{j + 1}" for j in range(K)]
    X = ds.X.astype(float)
    rows = []
    for test in tests:
        ms = max_samples if test != "fisherz" else None
        for alpha in alphas:
            jobs = [("naive", lambda c: discover(X, ds.observed, mode="observed", config=c).feature_graph.adj)]
            if K:
                jobs.append(("oracle", lambda c: discover(X, ds.observed, truth.H, hn, mode="augmented",
                                                          config=c).feature_graph.adj))
            if with_fci and test == "fisherz":
                jobs.append(("fci", lambda c: run_fci(X, ds.observed, c.alpha,
                                                      depth=-1 if c.max_k is None else c.max_k)))
            if ctx is not None:                         # u as a context node (CD-NOD style)
                jobs.append(("naive_u", lambda c: discover(X, ds.observed, mode="observed", config=c,
                                                           context=ctx, context_names=["u"]).feature_graph.adj))
                if K:
                    jobs.append(("oracle_u", lambda c: discover(X, ds.observed, truth.H, hn, mode="augmented",
                                                                config=c, context=ctx,
                                                                context_names=["u"]).feature_graph.adj))
            n_extra = {"oracle": K, "naive_u": 1, "oracle_u": K + 1}
            for method, fn in jobs:
                if (spec.name, method, test, str(alpha)) in done:
                    continue
                c = CausalConfig(alpha=alpha, indep_test=test, max_samples=ms, seed=seed,
                                 max_k=resolve_max_k("auto", p + n_extra.get(method, 0)))
                t0 = time.time()
                est = fn(c)
                row = dict(name=spec.name, bench_id=cfg_info["benchmark"], graph_id=cfg_info["graph_id"],
                           reference_type=cfg_info["reference_type"], mask_k=K, method=method,
                           indep_test=test, alpha=alpha, n_samples=len(X) if ms is None else min(ms, len(X)),
                           n_observed=p, seconds=round(time.time() - t0, 2),
                           **graph_scores(truth, est, oriented=method != "fci"))
                if cp is not None and method != "fci":
                    row.update(cpdag_scores(cp, est))
                rows.append(row)
    return spec.name, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="dataset directories / CSVs (with sidecars)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.001, 0.01, 0.05])
    ap.add_argument("--tests", nargs="+", default=["fisherz"], help="fisherz | rcit | kci | fastkci")
    ap.add_argument("--max-samples", type=int, default=None, help="row subsample for kernel tests")
    ap.add_argument("--fci", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="subsampling seed")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--context", default=None,
                    help="column used as a u context node: adds naive_u (PC on [u, X]) and oracle_u ([u, H, X])")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from cei_ivae.failure_modes.datasets import collect_specs

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs_csv = out / "runs.csv"
    old = pd.read_csv(runs_csv) if runs_csv.exists() else pd.DataFrame(columns=KEY)
    done = set(map(tuple, old[KEY].astype(str).to_numpy()))
    specs = [s for s in collect_specs(a.data) if s.ground_truth]
    jobs = [(s.to_dict(), a.tests, a.alphas, a.max_samples, a.fci, a.seed, done, a.context) for s in specs]
    print(f"{len(specs)} datasets, {a.workers} worker(s)", flush=True)

    new = []

    def collect(i, name, rows):
        new.extend(rows)
        print(f"[{i}/{len(jobs)}] {name}", flush=True)
        if new:                                         # checkpoint after every dataset
            pd.concat([old, pd.DataFrame(new)], ignore_index=True).to_csv(runs_csv, index=False)

    if a.workers > 1:
        from multiprocessing import get_context
        with get_context("spawn").Pool(a.workers) as pool:
            for i, (name, rows) in enumerate(pool.imap_unordered(score_dataset, jobs), 1):
                collect(i, name, rows)
    else:
        for i, j in enumerate(jobs, 1):
            collect(i, *score_dataset(j))

    runs = pd.read_csv(runs_csv)
    cols = ["proj_precision", "proj_recall", "proj_f1", "proj_shd", "dag_orient_acc", "cpdag_orient_acc",
            "cpdag_shd", "frac_confounded_pairs_linked", "n_est_edges", "proj_n_true", "seconds"]
    cols = [c for c in cols if c in runs]
    summ = (runs.groupby(["bench_id", "reference_type", "mask_k", "method", "indep_test", "alpha"])
            .agg(n_datasets=("name", "nunique"), **{c: (c, "mean") for c in cols}).round(3).reset_index())
    summ.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
