"""
RQ4 sub-question 4.5: can the ground-truth-free signals choose u and k?

For each world (u_role A: the world's own u modulates H), candidate proxies are iVAEs trained with
u in {true, coarse2, irrelevant, xfunc} and a VAE (no u), each with k = 1..5 (in-sample, two model
seeds). Every candidate is scored with the RQ4 signals; the analysis picks one candidate per world by
each signal and compares its F1 with the best candidate, naive PC and common defaults.

    python scripts/rq4/rq4_select_uk.py --n-per-family 25 --workers 9
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "rq4"))

from cei_ivae.proxy.generator import dataset_id  # noqa: E402
from cei_ivae.proxy.rq4 import U_VARIANTS, sample_worlds  # noqa: E402
from rq4_sweep import _worker  # noqa: E402
from cei_ivae.proxy.sweep import collect  # noqa: E402


def jobs_for(worlds, ks=(1, 2, 3, 4, 5)):
    jobs = []
    for cfg, seed in worlds:
        did = dataset_id(cfg, seed)
        base = dict(dataset_id=did, data=cfg.to_dict(), data_seed=seed, lpo=False, seed2=True)
        jobs.append(dict(base, job_id=f"{did}__none", proxy=dict(kind="none"), seed2=False))
        for k in ks:
            if k > cfg.n_observed - 3:
                continue
            for uv in U_VARIANTS:
                jobs.append(dict(base, job_id=f"{did}__ivae_u{uv}_k{k}", proxy=dict(kind="ivae", k=k), u_variant=uv))
            jobs.append(dict(base, job_id=f"{did}__vae_k{k}", proxy=dict(kind="vae", k=k)))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-family", type=int, default=25)
    ap.add_argument("--families", nargs="+", default=["linear", "mlp"])
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--name", default="rq4_select_uk")
    a = ap.parse_args()
    worlds = sample_worlds(a.n_per_family, tuple(a.families), seed=7, roles=("A",))
    worlds = [(c.__class__(**{**c.to_dict(), "n_samples": int(np.clip(c.n_samples, 2000, 5000)),
                              "n_observed": max(c.n_observed, 15),
                              "env_strength": "strong" if c.env_strength == "weak" else c.env_strength}), s)
              for c, s in worlds]
    worlds = [(c.__class__(**{**c.to_dict(), "hidden_children": min(c.hidden_children, c.n_observed)}), s) for c, s in worlds]
    jobs = jobs_for(worlds)
    out = ROOT / "results" / "proxy" / a.name
    for sub in ("parts", "adj", "errors"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    done = {p.stem for p in (out / "parts").glob("*.csv")}
    todo = [j for j in jobs if j["job_id"] not in done]
    todo.sort(key=lambda j: -j["data"]["n_samples"] * j["data"]["n_observed"] * (j["proxy"]["kind"] != "none"))
    print(f"{len(worlds)} worlds, {len(jobs)} jobs, running {len(todo)}", flush=True)
    opts = dict(with_nodes=False, with_eg=True)
    args = [(j, str(out), opts) for j in todo]
    t0 = time.time()
    from multiprocessing import get_context
    with get_context("spawn").Pool(a.workers) as pool:
        for i, (jid, err, sec) in enumerate(pool.imap_unordered(_worker, args), 1):
            print(f"[{i}/{len(args)}] {jid} {sec:.1f}s{' ERROR' if err else ''} (elapsed {time.time()-t0:.0f}s)", flush=True)
    collect(out)


if __name__ == "__main__":
    main()
