"""Second run of CAM-UV on the 30 worlds of E11, which also saves the pairs it marks as confounded (UBP/UCP). From the repository root:

    PYTHONPATH=src python docs/backlog/E11/marks.py [workers]

Needs pygam. Writes results/backlog/E11/marks/<job_id>.npz: `adj` (arrows) and `pairs` (marked pairs, symmetric). Resumes."""
import os
import sys
from multiprocessing import get_context
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np

from cei_ivae.proxy.baselines import run_baseline
from cei_ivae.proxy.generator import ProxyDataConfig, make_dataset
from cei_ivae.proxy.sweep import expand_jobs, load_config

OUT = Path("results/backlog/E11/marks")


def one(job):
    import warnings
    warnings.filterwarnings("ignore")
    f = OUT / f"{job['job_id']}.npz"
    if not f.exists():
        ds = make_dataset(ProxyDataConfig(**job["data"]), job["data_seed"])
        res = run_baseline("camuv", ds.X, ctx=ds.U[:, 1:], u=ds.u, alpha=0.01)       # as in sweep.run_job
        M = np.zeros_like(res.adj)
        for a, b in res.info["confounded_pairs"]:
            M[a, b] = M[b, a] = 1
        tmp = OUT / f".{job['job_id']}.tmp.npz"
        np.savez_compressed(tmp, adj=res.adj, pairs=M)
        tmp.replace(f)
    return job["job_id"]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = expand_jobs(load_config("configs/backlog/E11_baseline_camuv.yaml"))
    with get_context("spawn").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as pool:
        for i, j in enumerate(pool.imap_unordered(one, jobs), 1):
            print(i, j, flush=True)
