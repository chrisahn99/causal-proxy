"""Rescore the leave-one-out confounded set of finished pc_always runs, in every conditioning mode.

Reads only what a sweep has written (``parts/`` and ``adj/``). It never touches a running sweep and
does not refit the learner: it rebuilds each job's world and proxy (both deterministic given the job)
and reapplies ``scoring.loo_confounded_set`` to the saved CPDAG.

    PYTHONPATH=src python scripts/rescore_confounded_set.py \
        --config configs/common_ground/pilots/confounded_set.yaml \
        --out results/common_ground/pilots/confounded_set

Writes ``<out>/loo_rescored.csv`` (one row per job and mode), atomically.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from cei_ivae.proxy import CITester, ProxyDataConfig, ProxySpec, build_proxy, make_dataset
from cei_ivae.proxy import scoring as S
from cei_ivae.proxy.generator import world_id
from cei_ivae.proxy.sweep import expand_jobs, load_config

MODES = ("mb", "pa_und", "pa")


def rescore(job, adj_path, alpha):
    ds = make_dataset(ProxyDataConfig(**job["data"]), job["data_seed"])
    spec = ProxySpec(**job["proxy"])
    prov = build_proxy(spec, ds.X, ds.U, ds.H, seed=job["model_seed"])
    z = np.load(adj_path)
    rows = []
    for key in z.files:
        learner, test, a, cond_u, corr = key.split("|")[:5]
        if learner != "pc_always" or key.endswith("|marks"):
            continue
        U = ds.U[:, 1:] if int(cond_u) else None
        tester = CITester(ds.X, prov, method=test, extra=U, seed=job["model_seed"], correction=corr)
        for mode in MODES:
            est = S.loo_confounded_set(tester, z[key], alpha=alpha, mode=mode)
            rows.append(dict(job_id=job["job_id"], world_id=world_id(ds.config, job["data_seed"]),
                             hidden_children=ds.config.hidden_children, kind=spec.kind, encoder=prov.encoder,
                             learner=learner, ci_test=test, correction=corr, mode=mode,
                             **S.confounded_set_scores(ds.truth, est)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=0.01)
    a = ap.parse_args()
    out = Path(a.out)
    done = {p.stem for p in (out / "parts").glob("*.csv")}
    jobs = [j for j in expand_jobs(load_config(a.config)) if j["job_id"] in done]
    rows = []
    for i, job in enumerate(jobs, 1):
        rows += rescore(job, out / "adj" / f"{job['job_id']}.npz", a.alpha)
        print(f"[{i}/{len(jobs)}] {job['job_id']}", flush=True)
    tmp = out / ".loo_rescored.csv.tmp"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, out / "loo_rescored.csv")
    print(f"{len(rows)} rows -> {out / 'loo_rescored.csv'}")


if __name__ == "__main__":
    main()
