"""
RQ4 sweep runner: random-design worlds x proxies, with extended ground-truth-free signals
(see ``cei_ivae.proxy.rq4``). Resumable and parallel, same layout as ``scripts/proxy_sweep.py``:
``results/proxy/<name>/{parts,adj,errors}/`` and ``runs.csv``.

    python scripts/rq4/rq4_sweep.py --name rq4_main --n-per-family 70 --workers 9
    python scripts/rq4/rq4_sweep.py --name rq4_main --collect
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cei_ivae.proxy.rq4 import make_jobs, run_rq4_job, sample_worlds  # noqa: E402
from cei_ivae.proxy.sweep import collect  # noqa: E402

DEFAULT_KINDS = {"pca": {"lpo": True}, "ivae": {"lpo": True, "seed2": True},
                 "vae": {"lpo": False, "seed2": True, "ks": ["q"]},
                 "noisy_oracle": {"r2s": [0.8, 0.95, 0.99]}}


def _cost(job):
    d = job["data"]
    c = d["n_samples"] * d["n_observed"]
    k = job["proxy"]["kind"]
    if k in ("ivae", "vae"):
        c *= 50 * (1 + 15 * job["lpo"] + job["seed2"])
    return c


def _worker(args):
    job, out, opts = args
    import warnings
    warnings.filterwarnings("ignore")
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    out = Path(out)
    t0 = time.time()
    try:
        rows, adjs = run_rq4_job(job, **opts)
        tmp = out / "parts" / f".{job['job_id']}.csv.tmp"
        pd.DataFrame(rows).to_csv(tmp, index=False)
        np.savez_compressed(out / "adj" / f"{job['job_id']}.npz", **adjs)
        tmp.replace(out / "parts" / f"{job['job_id']}.csv")
        return job["job_id"], None, time.time() - t0
    except Exception:
        (out / "errors" / f"{job['job_id']}.txt").write_text(traceback.format_exc())
        return job["job_id"], "error", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--n-per-family", type=int, default=10)
    ap.add_argument("--families", nargs="+", default=["linear", "additive", "mlp"])
    ap.add_argument("--roles", nargs="+", default=["A", "A", "B", "D"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fixed", default="{}", help="JSON dict of ProxyDataConfig overrides")
    ap.add_argument("--kinds", default=json.dumps(DEFAULT_KINDS))
    ap.add_argument("--ks", nargs="+", default=["q-1", "q", "q+1", "q+2"])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--match")
    ap.add_argument("--no-nodes", action="store_true")
    ap.add_argument("--no-eg", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args()
    out = ROOT / "results" / "proxy" / a.name
    if a.collect:
        collect(out)
        return
    worlds = sample_worlds(a.n_per_family, tuple(a.families), seed=a.seed, roles=tuple(a.roles),
                           **json.loads(a.fixed))
    jobs = make_jobs(worlds, json.loads(a.kinds), ks=tuple(a.ks))
    if a.match:
        import re
        jobs = [j for j in jobs if re.search(a.match, j["job_id"])]
    print(f"{len(worlds)} worlds, {len(jobs)} jobs")
    if a.dry_run:
        print(pd.Series([j["proxy"]["kind"] for j in jobs]).value_counts().to_string())
        return
    for sub in ("parts", "adj", "errors"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    (out / "design.json").write_text(json.dumps(dict(vars(a)), indent=1))
    pd.DataFrame([dict(job_id=j["job_id"], dataset_id=j["dataset_id"], kind=j["proxy"]["kind"], **j["data"],
                       data_seed=j["data_seed"]) for j in jobs]).to_csv(out / "jobs.csv", index=False)
    done = {p.stem for p in (out / "parts").glob("*.csv")}
    todo = sorted([j for j in jobs if j["job_id"] not in done], key=_cost, reverse=True)
    if a.limit:
        todo = todo[:a.limit]
    opts = dict(with_nodes=not a.no_nodes, with_eg=not a.no_eg)
    print(f"running {len(todo)} ({len(done)} done) with {a.workers} workers -> {out}", flush=True)
    args = [(j, str(out), opts) for j in todo]
    t0 = time.time()
    if a.workers > 1:
        from multiprocessing import get_context
        with get_context("spawn").Pool(a.workers) as pool:
            for i, (jid, err, sec) in enumerate(pool.imap_unordered(_worker, args), 1):
                print(f"[{i}/{len(args)}] {jid} {sec:.1f}s{' ERROR' if err else ''} (elapsed {time.time()-t0:.0f}s)",
                      flush=True)
    else:
        for i, x in enumerate(args, 1):
            jid, err, sec = _worker(x)
            print(f"[{i}/{len(args)}] {jid} {sec:.1f}s{' ERROR' if err else ''}", flush=True)
    collect(out)


if __name__ == "__main__":
    main()
