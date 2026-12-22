"""
YAML-driven sweeps of the proxy study: worlds x proxies x model seeds x learners.

A sweep config has five sections (see ``configs/proxy/*.yaml``, ``configs/common_ground/*.yaml`` and
``docs/PROXY_STUDY.md``; the common-ground additions are described in ``docs/COMMON_GROUND.md``)::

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
Inside a job, every finished learner run is checkpointed to ``ckpt/<job_id>/`` (row + graphs, written
atomically), so a job interrupted after hours resumes at its first unfinished learner run; the checkpoint
directory is removed once the part is written. ``progress.log`` gets a timestamped line when each learner
run starts and ends (one learner run itself, e.g. one FCI call, is the smallest unit that can be lost).
``collect`` concatenates the parts into ``runs.csv``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import pickle
import shutil
import time
import traceback
from dataclasses import fields, replace
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

from . import scoring
from .baselines import BASELINES, LRPS_DEFAULTS, run_baseline
from .citests import CITester
from .diagnostics import DIAGNOSTICS
from .encoders import ProxySpec, build_proxy
from .generator import ProxyDataConfig, dataset_id, expand_data_grid, make_dataset, world_id
from .learners import NODE_LEARNERS, nodes_learner, pc_always
from .metrics import footprint_metrics, leakage, proxy_metrics, x_graph_metrics

DEFAULT_DISCOVERY = dict(learner=["pc_always"], ci_test=["fisherz"], alpha=[0.01], condition_on_u=[False],
                         correction=["none"], max_k=3, max_samples=1000, regressor="rff", timeout=None, use_tiers=True,
                         kci_width="empirical", lrps_alpha=LRPS_DEFAULTS["alpha"], lrps_beta=LRPS_DEFAULTS["beta"],
                         confounded_set_loo=False, confounded_set_loo_mode="mb", skip=[])
NONPAR_TESTS = ("gcm", "kci")
SCORE_BASED = ("ges", "lrps_ges", "r2sort")       # no CI test: run once per (world, alpha-free)


def _skip(rules: List[dict], ctx: dict) -> bool:
    """True if a ``discovery.skip`` rule matches the run context. A rule is a dict of conditions, all of which
    must hold: ``key: value`` or ``key: [values]`` (equality / membership), ``n_gt: N`` / ``n_le: N`` (on the
    number of rows used), and ``unless: [rule, ...]`` (exemptions). Keys: learner, ci_test, kind, encoder,
    transform, correction, condition_on_u, mechanism, hidden_children, n_observed.
    Example (Section 6.3: GCM at N <= 5000, and at 20000 only for none / oracle / LPO rows)::

        skip: [{ci_test: gcm, n_gt: 5000, unless: [{kind: [none, oracle]}, {encoder: [lpo_exact, lpo_blocks]}]}]
    """
    def holds(rule):
        for k, v in rule.items():
            if k == "unless":
                continue
            if k == "n_gt":
                if not ctx["n"] > v:
                    return False
            elif k == "n_le":
                if not ctx["n"] <= v:
                    return False
            elif isinstance(v, list):
                if ctx.get(k) not in v:
                    return False
            elif ctx.get(k) != v:
                return False
        return True
    return any(holds(r) and not any(holds(e) for e in r.get("unless", [])) for r in rules or [])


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
    used = set(data["grid"]) | set(data["fixed"])
    for blk in data.get("blocks") or []:
        used |= set(blk.get("grid", {})) | set(blk.get("fixed", {}))
    bad = used - known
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
            key = json.dumps(spec.id_dict(), sort_keys=True, default=str)
            if key not in seen:
                seen.add(key)
                out.append(spec)
    return out


def expand_jobs(cfg: dict) -> List[dict]:
    data = cfg["data"]
    proxies = expand_proxies(cfg["proxies"])
    mseeds = _seeds(cfg["model_seeds"])
    jobs = []
    if data.get("benchmarks"):                    # transfer sets (Section 5.3): one job per masked dataset
        from .transfer import benchmark_files
        b = data["benchmarks"]
        for ypath, spec in itertools.product(benchmark_files(b.get("root", "data/processed/benchmarks"),
                                                             b["sets"]), proxies):
            for ms in (mseeds if spec.stochastic else mseeds[:1]):
                h = hashlib.sha1(json.dumps({**spec.id_dict(), "model_seed": ms}, sort_keys=True,
                                            default=str).encode()).hexdigest()[:10]
                jobs.append(dict(job_id=f"{ypath.stem}__{spec.kind}_{h}", dataset_id=ypath.stem,
                                 benchmark_path=str(ypath), data={}, data_seed=0, proxy=spec.to_dict(),
                                 model_seed=ms))
        return jobs
    worlds = []
    for blk in data.get("blocks") or [data]:      # several data blocks (e.g. one-factor-at-a-time robustness)
        fixed = {**data.get("fixed", {}), **blk.get("fixed", {})} if blk is not data else data["fixed"]
        worlds += expand_data_grid(blk.get("grid", {}), fixed, _seeds(blk.get("seeds", data.get("seeds", 1))))
    worlds = list(dict.fromkeys((w, s) for w, s in [(json.dumps(c.to_dict(), sort_keys=True), s)
                                                    for c, s in worlds]))
    worlds = [(ProxyDataConfig(**json.loads(c)), s) for c, s in worlds]
    for (dcfg, dseed), spec in itertools.product(worlds, proxies):
        for ms in (mseeds if spec.stochastic else mseeds[:1]):
            did = dataset_id(dcfg, dseed)
            h = hashlib.sha1(json.dumps({**spec.id_dict(), "model_seed": ms}, sort_keys=True,
                                        default=str).encode()).hexdigest()[:10]
            jobs.append(dict(job_id=f"{did}__{spec.kind}_{h}", dataset_id=did, data=dcfg.to_dict(), data_seed=dseed,
                             proxy=spec.to_dict(), model_seed=ms))
    return jobs


def _job_cost(job: dict) -> float:
    p, d = job["proxy"], job["data"]
    if not d:                                       # benchmark job: small datasets
        return 1.0
    base = (d.get("n_eval") or d["n_samples"]) * d["n_observed"] / 1e4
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
    if learner in BASELINES:                       # no proxy: run on the kind "none" job only
        if provider.spec.kind != "none":
            return False
        if learner == "jci_fci":
            return cond_u                          # u is a node of the model: no "without u" variant
        if learner == "lrps_pc":
            return ci_test == "fisherz"
        return True
    if learner in NODE_LEARNERS:
        if provider.pair_dependent:
            return False
        if learner == "ges_nodes":
            return not cond_u                      # GES on [ẑ, X] has no u-context variant
        return True                                # u context and GCM go through ContextCIT
    return True


def _log(log: Optional[Path], job_id: str, key: str, msg: str) -> None:
    """Append one timestamped line to ``progress.log`` (small appends: safe across worker processes)."""
    if log is None:
        return
    with open(log, "a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} pid={os.getpid()} {job_id} {key} {msg}\n")


def _capped(fn, seconds):
    from ..synthetic.evaluate import _capped as cap
    return cap(fn, seconds)


def run_job(job: dict, cfg: dict, ckpt: Optional[Path] = None, log: Optional[Path] = None) -> tuple:
    """Run one job; returns (rows, adjacency dict)."""
    disc, diags = cfg["discovery"], cfg["diagnostics"]
    if job.get("benchmark_path"):
        from .transfer import load_masked
        ds = load_masked(job["benchmark_path"])
        dcfg = ds.config
        job = dict(job, data=dcfg.to_dict())
    else:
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
    base.update(world_id=(ds.descriptors["source_graph"] if job.get("benchmark_path")
                          else world_id(dcfg, job["data_seed"])), n_used=len(ds.X))
    if "sortability" in diags or cfg.get("common_ground"):
        base["desc_r2_sortability"] = scoring.r2_sortability(ds.X, ds.truth.D)
    base.update(proxy_metrics(ds.truth, prov))
    if "leakage" in diags:
        base.update(leakage(ds.truth, ds.X, prov, seed=job["model_seed"]))
    for name in diags:
        if name in DIAGNOSTICS:
            base.update(DIAGNOSTICS[name](ds.X, ds.U, ds.u, prov))

    U_ctx = ds.U[:, 1:]                            # one-hot u without its first level (empty if u has one level)
    rows, adjs = [], {}
    done_once = set()
    true_cpdag = scoring.dag_to_cpdag(ds.truth.D)
    for learner, test, alpha, cond_u, corr in itertools.product(disc["learner"], disc["ci_test"], disc["alpha"],
                                                               disc["condition_on_u"], disc["correction"]):
        if not _compatible(learner, test, cond_u, prov):
            continue
        if corr != "none" and (learner != "pc_always" or test != "fisherz" or spec.transform != "none"
                               or prov.posterior(()) is None and not prov.pair_dependent):
            continue                               # the correction is defined for native linear blocks only
        if _skip(disc["skip"], dict(learner=learner, ci_test=test, kind=spec.kind, encoder=prov.encoder,
                                    transform=spec.transform, correction=corr, condition_on_u=bool(cond_u),
                                    mechanism=dcfg.mechanism, n=len(ds.X),
                                    hidden_children=getattr(dcfg, "hidden_children", None),
                                    n_observed=getattr(dcfg, "n_observed", None))):
            continue
        if learner == "ges_nodes" or learner in SCORE_BASED:
            once = (learner, bool(cond_u))
            if once in done_once:
                continue
            done_once.add(once)
            test, alpha = "bic", np.nan
        key = f"{learner}|{test}|{alpha}|{int(bool(cond_u))}|{corr}"
        cfile = None
        if ckpt is not None:
            cfile = ckpt / (hashlib.sha1(key.encode()).hexdigest()[:16] + ".pkl")
            if cfile.exists():                     # finished before an interruption: reuse it
                with open(cfile, "rb") as fh:
                    c_row, c_adjs = pickle.load(fh)
                rows.append(c_row)
                adjs.update(c_adjs)
                _log(log, job["job_id"], key, "reused checkpoint")
                continue
        _log(log, job["job_id"], key, "start")
        max_samples = disc["max_samples"] if test in NONPAR_TESTS else None
        rows_idx = np.arange(len(ds.X))
        if max_samples and len(rows_idx) > max_samples:
            rows_idx = np.sort(np.random.default_rng(0).choice(len(rows_idx), max_samples, replace=False))
        ctx = U_ctx[rows_idx] if cond_u else None
        t1 = time.time()
        tester = None
        if learner == "pc_always":
            tester = CITester(ds.X, prov, method=test, extra=U_ctx if cond_u else None, max_samples=max_samples,
                              seed=job["model_seed"], regressor=disc["regressor"], correction=corr,
                              kci_width=disc["kci_width"])
            res = _capped(lambda: pc_always(tester, alpha=alpha, max_k=disc["max_k"]), disc["timeout"])
        elif learner in BASELINES:
            res = _capped(lambda: run_baseline(learner, ds.X[rows_idx], ctx=ctx, u=ds.u[rows_idx],
                                               ci_test=test, alpha=alpha, max_k=disc["max_k"],
                                               regressor=disc["regressor"], seed=job["model_seed"],
                                               lrps_alpha=disc["lrps_alpha"], lrps_beta=disc["lrps_beta"]),
                          disc["timeout"])
        else:
            Z = prov.get(())
            res = _capped(lambda: nodes_learner(learner, ds.X[rows_idx], Z[rows_idx], ci_test=test, alpha=alpha,
                                                max_k=disc["max_k"], use_tiers=disc["use_tiers"], context=ctx,
                                                regressor=disc["regressor"], seed=job["model_seed"],
                                                kci_width=disc["kci_width"]), disc["timeout"])
        row = dict(base, learner=learner, ci_test=test, alpha=alpha, condition_on_u=bool(cond_u), correction=corr,
                   seconds=round(time.time() - t1, 2), timeout=res is None,
                   n_test_rows=len(rows_idx) if learner != "pc_always" else tester.n)
        if res is not None:
            row.update(x_graph_metrics(ds.truth, res))
            row.update(footprint_metrics(ds.truth, prov, res))
            row.update(scoring.score(ds.truth, res, provider=prov, tester=tester,
                                     loo_cset=disc["confounded_set_loo"], alpha=alpha if alpha == alpha else 0.01,
                                     true_cpdag=true_cpdag, loo_mode=disc["confounded_set_loo_mode"]))
            row["output"] = res.output
            row.update({f"learner_{k}": v for k, v in res.info.items()
                        if k not in ("seconds", "confounded_pairs") and np.isscalar(v)})
            adjs[key] = res.adj.astype(np.int8)
            if res.marks is not None:
                adjs[key + "|marks"] = np.asarray(res.marks).astype(np.int8)
        rows.append(row)
        _log(log, job["job_id"], key, f"done {row['seconds']}s" + (" TIMEOUT" if row.get("timeout") else ""))
        if cfile is not None:
            mine = {k: v for k, v in adjs.items() if k == key or k == key + "|marks"}
            tmpf = cfile.with_suffix(".tmp")
            with open(tmpf, "wb") as fh:
                pickle.dump((row, mine), fh)
            os.replace(tmpf, cfile)                # a checkpoint is complete or absent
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
        ckpt = out / "ckpt" / job["job_id"]
        ckpt.mkdir(parents=True, exist_ok=True)
        rows, adjs = run_job(job, cfg, ckpt=ckpt, log=out / "progress.log")
        tmp = out / "parts" / f".{job['job_id']}.csv.tmp"
        pd.DataFrame(rows).to_csv(tmp, index=False)
        tmpa = out / "adj" / f".{job['job_id']}.tmp.npz"
        np.savez_compressed(tmpa, **adjs)
        os.replace(tmpa, out / "adj" / f"{job['job_id']}.npz")
        tmp.replace(out / "parts" / f"{job['job_id']}.csv")       # a part is complete or absent
        shutil.rmtree(ckpt, ignore_errors=True)
        return job["job_id"], None, time.time() - t0
    except Exception:
        (out / "errors" / f"{job['job_id']}.txt").write_text(traceback.format_exc())
        return job["job_id"], "error", time.time() - t0


# ----------------------------------------------------------------------------
# sweep
# ----------------------------------------------------------------------------
def config_digest(path: str | Path) -> str:
    """sha256 of the settings written in a config file; comments, layout and key order do not matter. Code
    defaults are not included, so a frozen config must state every setting it relies on.
    ``configs/common_ground/core.lock`` stores the digest of the frozen ``core.yaml``."""
    raw = yaml.safe_load(Path(path).read_text())
    return hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()


def _warn_if_mixed(out: Path, cfg: dict) -> None:
    """Job ids do not depend on the discovery settings, so resuming with other settings would mix two protocols
    in one folder. That can be intended (e.g. a new skip rule), so this warns instead of failing."""
    old = out / "config.yaml"
    if not old.exists() or not any((out / "parts").glob("*.csv")):
        return
    a = (yaml.safe_load(old.read_text()) or {}).get("discovery", {})
    diff = sorted(k for k in set(a) | set(cfg["discovery"]) if a.get(k) != cfg["discovery"].get(k))
    if diff:
        import warnings
        warnings.warn(f"{out} already holds results computed with other discovery settings ({', '.join(diff)}); "
                      f"finished jobs are kept as they are. Use a new --out to avoid mixing protocols.", stacklevel=3)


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
    for sub in ("parts", "adj", "errors", "ckpt"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    _warn_if_mixed(out, cfg)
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
                    print(f"{time.strftime('%H:%M:%S')} [{i}/{len(args)}] {jid} {sec:.1f}s"
                          + (" ERROR (see errors/)" if err else ""), flush=True)
    else:
        for i, a in enumerate(args, 1):
            jid, err, sec = _worker(a)
            n_err += err is not None
            if verbose:
                print(f"{time.strftime('%H:%M:%S')} [{i}/{len(args)}] {jid} {sec:.1f}s"
                  + (" ERROR (see errors/)" if err else ""), flush=True)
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
