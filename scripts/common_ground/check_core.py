"""Check the core config end to end on ONE DEVELOPMENT world per cell, and project the cost of the full run.

Uses data seed 1000 (never a scored world: those are 0-19) and one model seed. Every learner run is capped at
``--cap`` seconds, so the check itself stays short; a run that hits the cap counts for ``cap`` seconds, which
makes the projection a LOWER bound. The projection covers only the sample sizes given by ``--n``.

    python scripts/common_ground/check_core.py --workers 8              # N = 1000
    python scripts/common_ground/check_core.py --workers 8 --n 1000 5000
"""
import argparse
import os
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")

import pandas as pd

from cei_ivae.proxy import ProxySpec
from cei_ivae.proxy.sweep import _seeds, collect, expand_jobs, load_config, run_sweep

DEV_SEED = 1000


def check_config(path, n_eval, cap):
    cfg = load_config(path)
    cfg["name"] += "_check"
    cfg["data"] = dict(cfg["data"], seeds=[DEV_SEED], grid=dict(cfg["data"]["grid"], n_eval=list(n_eval)))
    cfg["model_seeds"] = [0]
    cfg["discovery"] = dict(cfg["discovery"], timeout=cap)
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/common_ground/core.yaml")
    ap.add_argument("--n", nargs="+", type=int, default=[1000])
    ap.add_argument("--cap", type=float, default=60)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/common_ground/core_check")
    a = ap.parse_args()
    cfg = check_config(a.config, a.n, a.cap)
    run_sweep(cfg, a.out, workers=a.workers)
    df = collect(a.out, verbose=False)
    df = df[df.n_used.isin(a.n)]
    errors = list((Path(a.out) / "errors").glob("*.txt"))
    df["capped"] = df.timeout.astype(bool)

    t = df.groupby(["learner", "ci_test"]).agg(runs=("seconds", "size"), mean_s=("seconds", "mean"),
                                               max_s=("seconds", "max"), capped=("capped", "sum"),
                                               skel_f1=("skel_f1", "mean"))
    print("\n" + t.round(2).to_string())
    want = set(cfg["discovery"]["learner"])
    print(f"\nlearners never run: {sorted(want - set(df.learner)) or 'none'}   failed jobs: {len(errors)}")

    # projection: cost of each checked job x number of jobs of the full config with the same cell and proxy
    job = df.groupby("job_id").agg(cell=("dataset_id", "first"), proxy=("proxy_seconds", "first"),
                                   learn=("seconds", "sum"), mechanism=("mechanism", "first"),
                                   c=("hidden_children", "first"), n=("n_used", "first"))
    full = load_config(a.config)
    seeds, model_seeds = len(_seeds(full["data"]["seeds"])), len(_seeds(full["model_seeds"]))
    stochastic = {j["job_id"]: ProxySpec(**j["proxy"]).stochastic for j in expand_jobs(cfg)}
    job["repeats"] = [model_seeds if stochastic[i] else 1 for i in job.index]
    job["cpu_h"] = (job.proxy + job.learn) * job.repeats * seeds / 3600
    p = job.pivot_table(index=["mechanism", "c"], columns="n", values="cpu_h", aggfunc="sum")
    print(f"\nprojected CPU-hours of the full core at N in {a.n} (LOWER bound, runs capped at {a.cap:.0f} s; "
          f"{int(job.repeats.sum()) * seeds} jobs):\n{p.round(1).to_string()}")
    print(f"total {job.cpu_h.sum():.0f} CPU-h, i.e. {job.cpu_h.sum() / a.workers:.1f} h on {a.workers} workers")


if __name__ == "__main__":
    main()
