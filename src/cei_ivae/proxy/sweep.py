"""
YAML-driven sweeps of the proxy study: worlds x proxies x model seeds x learners.

A sweep config has five sections (see ``configs/proxy/*.yaml`` and ``docs/PROXY_STUDY.md``)::

    name: my_sweep
    data:                         # synthetic worlds: cartesian product of `grid`, on top of `fixed`
      grid:  {n_observed: [10, 30], hidden_children: [2, 5], n_samples: [1000, 5000]}
      fixed: {n_hidden: 3, mechanism: linear, modulation: variance, u_role: A}
      seeds: 10                   # an int n means seeds 0..n-1; or an explicit list
    proxies:                      # list of proxy specs; list-valued fields are expanded
      - {kind: none}
      - {kind: oracle}
      - {kind: ivae, k: [q, q+1], encoder: [insample, lpo_blocks]}
    model_seeds: 3                # seeds of the encoders (deterministic proxies run once)
    discovery:
      learner: [pc_always, pc_nodes]
      ci_test: [fisherz]
      alpha: [0.01]
      condition_on_u: [false]
      max_k: 3
    diagnostics: [spectrum, copy, factorization, ux, elbo, leakage]   # + edge_growth (costly)

One **job** = one (world, proxy, model seed). It builds the proxy once (the expensive part), then runs
every compatible learner / test / alpha on it, and writes ``parts/<job_id>.csv`` (one row per learner
run) and ``adj/<job_id>.npz`` (the estimated graphs). Jobs already on disk are skipped, so an
interrupted sweep resumes where it stopped, and an enlarged config only runs the new jobs.
``collect`` concatenates the parts into ``runs.csv``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import time
import traceback
from dataclasses import fields, replace
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

from .citests import CITester
from .diagnostics import DIAGNOSTICS
from .encoders import ProxySpec, build_proxy
from .generator import ProxyDataConfig, dataset_id, expand_data_grid, make_dataset
from .learners import NODE_LEARNERS, nodes_learner, pc_always
from .metrics import footprint_metrics, leakage, proxy_metrics, x_graph_metrics

DEFAULT_DISCOVERY = dict(learner=["pc_always"], ci_test=["fisherz"], alpha=[0.01], condition_on_u=[False],
                         correction=["none"], max_k=3, max_samples=1000, regressor="rff", timeout=None, use_tiers=True)
NONPAR_TESTS = ("gcm", "kci")


# ----------------------------------------------------------------------------
# config
# ----------------------------------------------------------------------------
def _seeds(v) -> List[int]:
    if isinstance(v, int):
        return list(range(v))
    return [int(s) for s in v]


def _as_list(v):
    return v if isinstance(v, list) else [v]


def load_config(path_or_dict) -> dict:
    cfg = path_or_dict if isinstance(path_or_dict, dict) else yaml.safe_load(Path(path_or_dict).read_text())
    cfg = dict(cfg)
    cfg.setdefault("name", "sweep")
    cfg.setdefault("model_seeds", 1)
    cfg.setdefault("diagnostics", ["spectrum", "copy", "factorization", "ux", "elbo", "leakage"])
    disc = {**DEFAULT_DISCOVERY, **(cfg.get("discovery") or {})}
    for k in ("learner", "ci_test", "alpha", "condition_on_u", "correction"):
        disc[k] = _as_list(disc[k])
    cfg["discovery"] = disc
    data = cfg.get("data") or {}
    data.setdefault("grid", {})
    data.setdefault("fixed", {})
    data.setdefault("seeds", 1)
    cfg["data"] = data
    known = {f.name for f in fields(ProxyDataConfig)}
    bad = (set(data["grid"]) | set(data["fixed"])) - known
    if bad:
        raise ValueError(f"unknown data fields {sorted(bad)}; known: {sorted(known)}")
    return cfg


def expand_proxies(entries: List[dict]) -> List[ProxySpec]:
    known = {f.name for f in fields(ProxySpec)}
    out, seen = [], set()
    for e in entries:
        bad = set(e) - known
        if bad:
            raise ValueError(f"unknown proxy fields {sorted(bad)}; known: {sorted(known)}")
        list_keys = [k for k, v in e.items() if isinstance(v, list)]
        for vals in itertools.product(*[e[k] for k in list_keys]):
            spec = ProxySpec(**{**e, **dict(zip(list_keys, vals))})
            if not spec.uses_encoder:
                spec = replace(spec, encoder="insample")
            spec.validate()
            key = json.dumps(spec.to_dict(), sort_keys=True, default=str)
            if key not in seen:
                seen.add(key)
                out.append(spec)
    return out


def expand_jobs(cfg: dict) -> List[dict]:
    data = cfg["data"]
    worlds = expand_data_grid(data["grid"], data["fixed"], _seeds(data["seeds"]))
    proxies = expand_proxies(cfg["proxies"])
    mseeds = _seeds(cfg["model_seeds"])
    jobs = []
    for (dcfg, dseed), spec in itertools.product(worlds, proxies):
        for ms in (mseeds if spec.stochastic else mseeds[:1]):
            did = dataset_id(dcfg, dseed)
            h = hashlib.sha1(json.dumps({**spec.to_dict(), "model_seed": ms}, sort_keys=True,
                                        default=str).encode()).hexdigest()[:10]
            jobs.append(dict(job_id=f"{did}__{spec.kind}_{h}", dataset_id=did, data=dcfg.to_dict(), data_seed=dseed,
                             proxy=spec.to_dict(), model_seed=ms))
    return jobs


def _job_cost(job: dict) -> float:
    p, d = job["proxy"], job["data"]
    base = d["n_samples"] * d["n_observed"] / 1e4
    if p["kind"] in ("vae", "ivae"):
        n_enc = {"insample": 1, "crossfit": p["folds"], "lpo_blocks": p["blocks"] * (p["blocks"] + 1) / 2,
                 "lpo_exact": d["n_observed"] ** 2 / 2, "lno_true": d["n_observed"] ** 2 / 2,
                 "lno_est": d["n_observed"] ** 2 / 2}[p["encoder"]]
        return 50 * n_enc * base
    return base


# ----------------------------------------------------------------------------
# one job
# ----------------------------------------------------------------------------
def _compatible(learner: str, ci_test: str, cond_u: bool, provider) -> bool:
    if learner in NODE_LEARNERS:
        if provider.pair_dependent or cond_u:
            return False
        if learner == "ges_nodes":
            return True
        return ci_test in ("fisherz", "kci")
    return True


def _capped(fn, seconds):
    from ..synthetic.evaluate import _capped as cap
    return cap(fn, seconds)


def run_job(job: dict, cfg: dict) -> tuple:
    """Run one job; returns (rows, adjacency dict)."""
    disc, diags = cfg["discovery"], cfg["diagnostics"]
    dcfg = ProxyDataConfig(**job["data"])
    ds = make_dataset(dcfg, job["data_seed"])
    spec = ProxySpec(**job["proxy"])
    t0 = time.time()
    prov = build_proxy(spec, ds.X, ds.U, ds.H, seed=job["model_seed"],
                       adjacency=(ds.truth.D + ds.truth.D.T) > 0 if spec.encoder == "lno_true" else None)
    proxy_seconds = time.time() - t0

    base = dict(job_id=job["job_id"], dataset_id=job["dataset_id"], data_seed=job["data_seed"],
                **{f"{k}": v for k, v in job["data"].items()}, q=ds.q,
                **{f"desc_{k}": v for k, v in ds.descriptors.items()},
                proxy=spec.label(), kind=spec.kind, k_requested=str(spec.k), k=prov.k,
                encoder=prov.encoder, transform=spec.transform,
                r2_target=spec.r2 if spec.kind == "noisy_oracle" else np.nan,
                preset=spec.preset if spec.kind in ("vae", "ivae") else "",
                model_seed=job["model_seed"], proxy_seconds=round(proxy_seconds, 2))
    base.update(proxy_metrics(ds.truth, prov))
    if "leakage" in diags:
        base.update(leakage(ds.truth, ds.X, prov, seed=job["model_seed"]))
    for name in diags:
        if name in DIAGNOSTICS:
            base.update(DIAGNOSTICS[name](ds.X, ds.U, ds.u, prov))

    U_ctx = ds.U[:, 1:] if ds.U.shape[1] > 1 else ds.U
    rows, adjs = [], {}
    ges_done = False
    for learner, test, alpha, cond_u, corr in itertools.product(disc["learner"], disc["ci_test"], disc["alpha"],
                                                               disc["condition_on_u"], disc["correction"]):
        if not _compatible(learner, test, cond_u, prov):
            continue
        if corr != "none" and (learner != "pc_always" or test != "fisherz" or prov.posterior(()) is None
                               and not prov.pair_dependent):
            continue
        if learner == "ges_nodes":
            if ges_done:
                continue
            ges_done, test, alpha = True, "bic", np.nan
        max_samples = disc["max_samples"] if test in NONPAR_TESTS else None
        t1 = time.time()
        if learner == "pc_always":
            tester = CITester(ds.X, prov, method=test, extra=U_ctx if cond_u else None, max_samples=max_samples,
                              seed=job["model_seed"], regressor=disc["regressor"], correction=corr)
            res = _capped(lambda: pc_always(tester, alpha=alpha, max_k=disc["max_k"]), disc["timeout"])
        else:
            rows_idx = np.arange(len(ds.X))
            if max_samples and len(rows_idx) > max_samples:
                rows_idx = np.sort(np.random.default_rng(0).choice(len(rows_idx), max_samples, replace=False))
            Z = prov.get(())
            res = _capped(lambda: nodes_learner(learner, ds.X[rows_idx], Z[rows_idx], ci_test=test, alpha=alpha,
                                                max_k=disc["max_k"], use_tiers=disc["use_tiers"]), disc["timeout"])
        row = dict(base, learner=learner, ci_test=test, alpha=alpha, condition_on_u=bool(cond_u), correction=corr,
                   seconds=round(time.time() - t1, 2), timeout=res is None)
        if res is not None:
            row.update(x_graph_metrics(ds.truth, res))
            row.update(footprint_metrics(ds.truth, prov, res))
            row.update({f"learner_{k}": v for k, v in res.info.items() if k != "seconds"})
            adjs[f"{learner}|{test}|{alpha}|{int(bool(cond_u))}|{corr}"] = res.adj.astype(np.int8)
        rows.append(row)
    lno = {k: v for k, v in prov.info.items() if k.startswith("lno_")}     # leave-neighbourhood-out stats
    for r in rows:
        r.update(lno)

    if "edge_growth" in diags:
        counts = []
        for frac in (0.25, 0.5, 1.0):
            n = len(ds.X)
            idx = np.sort(np.random.default_rng(1).choice(n, int(frac * n), replace=False))
            tester = CITester(ds.X, prov, method="fisherz", rows=idx)
            counts.append(int(np.triu(pc_always(tester, alpha=disc["alpha"][0], max_k=disc["max_k"],
                                                footprints=False, orient_edges=False).adj, 1).sum()))
        eg = dict(eg_edges_25=counts[0], eg_edges_50=counts[1], eg_edges_100=counts[2],
                  eg_slope=float(np.polyfit(np.log2([0.25, 0.5, 1.0]), counts, 1)[0]))
        for r in rows:
            r.update(eg)
    return rows, adjs


def _worker(args):
    job, cfg, out = args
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
        rows, adjs = run_job(job, cfg)
        tmp = out / "parts" / f".{job['job_id']}.csv.tmp"
        pd.DataFrame(rows).to_csv(tmp, index=False)
        np.savez_compressed(out / "adj" / f"{job['job_id']}.npz", **adjs)
        tmp.replace(out / "parts" / f"{job['job_id']}.csv")       # a part is complete or absent
        return job["job_id"], None, time.time() - t0
    except Exception:
        (out / "errors" / f"{job['job_id']}.txt").write_text(traceback.format_exc())
        return job["job_id"], "error", time.time() - t0


# ----------------------------------------------------------------------------
# sweep
# ----------------------------------------------------------------------------
def run_sweep(config, out: str | Path, workers: int = 1, limit: Optional[int] = None, match: Optional[str] = None,
              dry_run: bool = False, verbose: bool = True) -> pd.DataFrame:
    """Run (or resume) a sweep; returns the job table. Results: ``collect(out)``."""
    import re
    cfg = load_config(config)
    out = Path(out)
    jobs = expand_jobs(cfg)
    if match:
        jobs = [j for j in jobs if re.search(match, j["job_id"])]
    table = pd.DataFrame([dict(job_id=j["job_id"], dataset_id=j["dataset_id"], kind=j["proxy"]["kind"],
                               encoder=j["proxy"]["encoder"], model_seed=j["model_seed"]) for j in jobs])
    if dry_run:
        if verbose:
            print(f"{len(jobs)} jobs ({table.dataset_id.nunique() if len(jobs) else 0} worlds)")
            if len(jobs):
                print(table.groupby(["kind", "encoder"]).size().to_string())
        return table
    for sub in ("parts", "adj", "errors"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    table.to_csv(out / "jobs.csv", index=False)
    done = {p.stem for p in (out / "parts").glob("*.csv")}
    todo = [j for j in jobs if j["job_id"] not in done]
    todo.sort(key=_job_cost, reverse=True)                 # long jobs first: better load balance
    if limit is not None:
        todo = todo[:limit]
    if verbose:
        print(f"{len(jobs)} jobs, {len(done & set(table.job_id))} already done, running {len(todo)} "
              f"with {workers} worker(s) -> {out}", flush=True)
    args = [(j, cfg, str(out)) for j in todo]
    n_err = 0
    if workers > 1 and args:
        from multiprocessing import get_context
        with get_context("spawn").Pool(workers) as pool:
            for i, (jid, err, sec) in enumerate(pool.imap_unordered(_worker, args), 1):
                n_err += err is not None
                if verbose:
                    print(f"[{i}/{len(args)}] {jid} {sec:.1f}s" + (" ERROR (see errors/)" if err else ""), flush=True)
    else:
        for i, a in enumerate(args, 1):
            jid, err, sec = _worker(a)
            n_err += err is not None
            if verbose:
                print(f"[{i}/{len(args)}] {jid} {sec:.1f}s" + (" ERROR (see errors/)" if err else ""), flush=True)
    if verbose and n_err:
        print(f"{n_err} job(s) failed; tracebacks in {out / 'errors'}")
    collect(out, verbose=verbose)
    return table


def collect(out: str | Path, verbose: bool = True) -> pd.DataFrame:
    """Concatenate ``parts/*.csv`` into ``runs.csv`` (one row per learner run)."""
    out = Path(out)
    parts = sorted((out / "parts").glob("*.csv"))
    if not parts:
        if verbose:
            print("no finished jobs yet")
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df.to_csv(out / "runs.csv", index=False)
    if verbose:
        print(f"{len(df)} rows from {len(parts)} jobs -> {out / 'runs.csv'}")
    return df
