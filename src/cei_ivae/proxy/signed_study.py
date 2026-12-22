"""
The signed-coupling study: the small experiment to run before any sweep (docs/SIGNED_COUPLING.md).

Six studies, each a list of independent jobs (one job = one world), driven by a YAML file with ``study:``

``signed``       native, reflected and zero-coupling version of every proxy: moment checks, frozen oracle bank,
                 replay of the searched queries, first divergences, graphs
``corrections``  encoder input (full / pair withheld) x what is done with the posterior (mean, + variance, calibrated,
                 one draw, 50 % removal), against tuned LRpS
``second_view``  the proxy of one measurement used to test a second one, Fisher-z and GCM
``swap``         reflect the proxy for one pair at a time: effect of the pair's own tests vs effect of the search
``natural``      unmodified encoders whose recovery and leakage happen to match: do their graphs agree?
``null``         fixed parameters, fresh samples, everything refitted: population target vs calibration of the test

Every job writes its tables atomically to ``<out>/parts/<job>/<table>.csv.gz`` and is skipped when done, so several
people can run disjoint seeds and merge the folders by copying them. Neural blocks are kept in ``<out>/blocks/``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import shutil
import time
import traceback
from dataclasses import fields
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

from . import scoring
from .baselines import run_baseline
from .citests import CITester
from .coupling import BlockProvider, Coupler, hybrid, linear_posterior, materialise, polynomial_basis, \
    signed_decomposition, withheld_sets
from .encoders import NEURAL, ProxySpec, build_proxy
from .generator import ProxyDataConfig, make_dataset, reference_rows, second_measurement, world_id
from .learners import LearnerResult, pc_always
from .linear_world import linear_world, pure_child_world
from .queries import RecordingTester, first_divergence, oracle_bank, replay, union_queries

Tables = Dict[str, pd.DataFrame]


# ----------------------------------------------------------------------------
# shared pieces
# ----------------------------------------------------------------------------
def spec_label(p: dict) -> str:
    enc = {"insample": "full", "lpo_exact": "lpo", "lpo_blocks": "lpo", "lpo_neighbours": "lpo_neighbours",
           "lpo_component": "lpo_component"}[p.get("encoder", "insample")]
    return f"{p['kind']}|{enc}"


def get_blocks(p: dict, ds, dcfg: ProxyDataConfig, seed: int, model_seed: int = 0,
               cache: Optional[Path] = None) -> BlockProvider:
    """Blocks of one proxy. ``kind: exact`` is the linear posterior with moments from rows outside the evaluation
    sample. Neural blocks are read from ``cache`` when they were trained before."""
    if p["kind"] == "exact":
        enc = p.get("encoder", "insample")
        held = withheld_sets(ds.truth.D, enc) if enc in ("lpo_neighbours", "lpo_component") else None
        return linear_posterior(ds.X, *reference_rows(dcfg, seed), encoder=enc, withheld=held)
    spec = ProxySpec(**p)
    path = None
    if cache is not None and spec.kind in NEURAL:
        h = hashlib.sha1(json.dumps({**spec.id_dict(), "m": model_seed}, sort_keys=True, default=str).encode())
        path = cache / f"{ds.dataset_id}__{spec.kind}_{h.hexdigest()[:10]}.npz"
        if path.exists():
            return BlockProvider.load(path)
    bp = materialise(build_proxy(spec, ds.X, ds.U, ds.H, seed=model_seed), spec_label(p))
    if path is not None:
        bp.save(path)
    return bp


def run_pc(X, bp, ctx, test="fisherz", correction="none", alpha=0.01, max_k=3, seed=0):
    rec = RecordingTester(CITester(X, bp, method=test, extra=ctx, correction=correction, seed=seed))
    t0 = time.time()
    res = pc_always(rec, alpha=alpha, max_k=max_k, footprints=False, orient_edges=False)
    return (res.adj != 0).astype(int), rec, time.time() - t0


def _scores(truth, adj) -> dict:
    s = scoring.skeleton_scores(truth, adj)
    return {k: s[k] for k in ("skel_f1", "skel_precision", "skel_recall", "skel_n_edges", "T_missed", "C_linked",
                              "O_linked", "T_recall", "C_linked_share", "O_linked_share")}


def _decide(tester, bank, alpha) -> np.ndarray:
    return replay(tester, zip(bank.i, bank.j, bank.S)) <= alpha       # True = "dependent"


# ----------------------------------------------------------------------------
# study 1: signed prediction
# ----------------------------------------------------------------------------
def signed_job(job: dict, cfg: dict, cache: Path) -> Tables:
    alpha, max_k = cfg.get("alpha", 0.01), cfg.get("max_k", 3)
    dcfg = ProxyDataConfig(**job["data"])
    ds = make_dataset(dcfg, job["seed"])
    ctx = ds.U[:, 1:].astype(float)
    X, H, d, q = ds.X, ds.H, ds.X.shape[1], ds.q
    bank = oracle_bank(ds.truth)
    cpl = Coupler(X, H, ctx, seed=job["seed"])
    graphs, banks, replays, divs = [], [], [], []
    for ref, bp in (("none", None), ("oracle", BlockProvider(d, {(): H}, {p: () for p in itertools.combinations(
            range(d), 2)}))):
        adj, _, sec = run_pc(X, bp, ctx, alpha=alpha, max_k=max_k)
        dep = _decide(CITester(X, bp, extra=ctx), bank, alpha)
        graphs.append(dict(proxy=ref, arm="native", seconds=sec, bank_error=float((dep != bank.truth_dep).mean()),
                           **_scores(ds.truth, adj)))
    e = ctx.shape[1]
    for p in cfg["proxies"]:
        lab = spec_label(p)
        nat = get_blocks(p, ds, dcfg, job["seed"], cfg.get("model_seed", 0), cache)
        arms = {"native": nat.map(lambda k, Z: Z), "reflected": nat.map(lambda k, Z: cpl(Z, -1.0)),
                "zero": nat.map(lambda k, Z: cpl(Z, 0.0))}
        dose = dict(native=1.0, reflected=-1.0, zero=0.0)
        runs, dec, rho = {}, {}, {}
        for arm, bp in arms.items():
            adj, rec, sec = run_pc(X, bp, ctx, alpha=alpha, max_k=max_k)
            runs[arm] = rec.log
            dec[arm] = _decide(CITester(X, bp, extra=ctx), bank, alpha)
            t = CITester(X, bp, extra=ctx)
            rho[arm] = np.array([t.partial_corr(i, j, S) for i, j, S in zip(bank.i, bank.j, bank.S)])
            errs = pd.DataFrame([cpl.moment_errors(nat.get(k), bp.get(k), dose[arm], H)
                                 for k in list(nat.blocks)[:20]]).max().to_dict()
            pc_edges = [adj[i, j] for i, j in zip(bank.i, bank.j)]
            graphs.append(dict(proxy=lab, arm=arm, seconds=sec, bank_error=float((dec[arm] != bank.truth_dep).mean()),
                               r2=float(np.mean([cpl.recovery_r2(bp.get(k), H) for k in list(bp.blocks)[:10]])),
                               jaccard=np.nan, **errs, **_scores(ds.truth, adj)))
            arms[arm] = (bp, adj)
            dec[arm + "_edge"] = np.array(pc_edges, bool)
        for g in graphs[-3:]:
            g["jaccard"] = scoring.jaccard_distance(arms["native"][1], arms[g["arm"]][1])

        # frozen bank: decisions, leakage and the signed decomposition of the native block, per pair
        C, comp = {}, []
        for k, Z in nat.blocks.items():
            C[k] = np.cov(np.column_stack([X, H, Z, ctx]), rowvar=False)
        kz = nat.k
        for i, j, S in zip(bank.i, bank.j, bank.S):
            key = nat.pair_key(i, j)
            D = signed_decomposition(C[key], (i, j), range(d, d + q), range(d + q, d + q + kz),
                                     list(S) + list(range(d + q + kz, d + q + kz + e)))
            comp.append(dict(rho_h=D["rho_h"], rho_unsigned=D["rho_unsigned"], **{t: float(D[t][0, 1]) for t in ("residual", "signed", "squared")}))
        if nat.pair_dependent:
            leak = np.array([cpl.leakage(nat.get(nat.pair_key(i, j)), [(i, j)])[0] for i, j in zip(bank.i, bank.j)])
        else:
            leak = cpl.leakage(nat.get(()))
        b = pd.concat([bank.assign(size_S=bank.S.map(len)).drop(columns="S"), pd.DataFrame(comp)], axis=1)
        for arm in ("native", "reflected", "zero"):
            b[f"rho_{arm}"], b[f"dep_{arm}"], b[f"edge_{arm}"] = rho[arm], dec[arm], dec[arm + "_edge"]
        banks.append(b.assign(leak=leak, proxy=lab))

        # replay of the union of the searched queries, then first divergences
        for other in ("reflected", "zero"):
            Q = union_queries(runs["native"], runs[other])
            pa = replay(CITester(X, arms["native"][0], extra=ctx), Q) <= alpha
            pb = replay(CITester(X, arms[other][0], extra=ctx), Q) <= alpha
            r = pd.DataFrame(dict(level=[len(S) for *_, S in Q], flip=pa != pb))
            replays.append(r.groupby("level").flip.agg(["size", "sum"]).reset_index().assign(proxy=lab, other=other))
            divs.append(first_divergence(runs["native"], runs[other], alpha).merge(bank[["i", "j", "cls"]])
                        .assign(proxy=lab, other=other))
    return dict(graphs=pd.DataFrame(graphs), bank=pd.concat(banks), replay=pd.concat(replays),
                divergence=pd.concat(divs))


# ----------------------------------------------------------------------------
# study 2: competing corrections
# ----------------------------------------------------------------------------
ARMS = {"mean": "none", "variance": "naive", "calibrated": "posterior", "half": "half", "draw": None}


def cross_moment_departure(X, H, bp, pairs) -> float:
    """Mean over ``pairs`` of ||Cov(Y, H) - Cov(Y, m)||_F / ||Cov(Y, H)||_F, with m = L(H | block), the block aligned
    with H. Zero for a posterior that saw the pair; the missing E[Cov(Y, H | W)] when it was withheld."""
    Hc, Xc, n, m = H - H.mean(0), X - X.mean(0), len(X), {}
    for k, Z in bp.blocks.items():
        Zc = Z - Z.mean(0)
        m[k] = Zc @ np.linalg.lstsq(Zc, Hc, rcond=None)[0]
    out = []
    for i, j in pairs:
        Y = Xc[:, [i, j]]
        ch, cm = Y.T @ Hc / n, Y.T @ m[bp.pair_key(i, j)] / n
        out.append(np.linalg.norm(ch - cm) / np.linalg.norm(ch))
    return float(np.mean(out))


def corrections_job(job: dict, cfg: dict, cache: Path) -> Tables:
    alpha, max_k = cfg.get("alpha", 0.01), cfg.get("max_k", 3)
    dcfg = ProxyDataConfig(**job["data"])
    ds = make_dataset(dcfg, job["seed"])
    ctx = ds.U[:, 1:].astype(float)
    X, H, d = ds.X, ds.H, ds.X.shape[1]
    bank = oracle_bank(ds.truth)
    hc = ds.truth.hidden_children.astype(bool)
    shared = [(i, j) for i, j in itertools.combinations(range(d), 2) if (hc[:, i] & hc[:, j]).any()]
    rows = []

    def add(proxy, arm, adj, sec, tester=None, **kw):
        r = dict(proxy=proxy, arm=arm, seconds=sec, **_scores(ds.truth, adj), **kw)
        if tester is not None:
            rho = np.array([tester.partial_corr(i, j, S) for i, j, S in zip(bank.i, bank.j, bank.S)])
            dep = _decide(tester, bank, alpha)
            for c in "TCO":
                m = (bank.cls == c).to_numpy()
                if m.any():
                    r[f"bank_absrho_{c}"], r[f"bank_dep_{c}"] = float(np.abs(rho[m]).mean()), float(dep[m].mean())
        rows.append(r)
    full = BlockProvider(d, {(): H}, {p: () for p in itertools.combinations(range(d), 2)})
    for lab, bp in (("none", None), ("oracle", full)):
        adj, _, sec = run_pc(X, bp, ctx, alpha=alpha, max_k=max_k)
        add(lab, "mean", adj, sec, CITester(X, bp, extra=ctx))
    for b in cfg.get("baselines", []):
        t0 = time.time()
        res: LearnerResult = run_baseline(b, X, ctx=ctx, u=ds.u, ci_test="fisherz", alpha=alpha, max_k=max_k,
                                          lrps_alpha=0.015, lrps_beta=0.03)
        add(b, "baseline", scoring.xx_skeleton(res), time.time() - t0)
    for p in cfg["proxies"]:
        bp = get_blocks(p, ds, dcfg, job["seed"], cfg.get("model_seed", 0), cache)
        dep = cross_moment_departure(X, H, bp, shared)
        for arm in cfg.get("arms", list(ARMS)):
            if arm == "calibrated" and not bp.pair_dependent:
                continue                                      # identical to "variance" when the encoder saw the pair
            b2, corr = (bp.draw(job["seed"]), "none") if arm == "draw" else (bp, ARMS[arm])
            adj, _, sec = run_pc(X, b2, ctx, correction=corr, alpha=alpha, max_k=max_k)
            add(spec_label(p), arm, adj, sec, CITester(X, b2, extra=ctx, correction=corr), departure=dep)
    return dict(graphs=pd.DataFrame(rows))


# ----------------------------------------------------------------------------
# study 3: second measurement
# ----------------------------------------------------------------------------
def second_view_job(job: dict, cfg: dict, cache: Path) -> Tables:
    alpha, max_k = cfg.get("alpha", 0.01), cfg.get("max_k", 3)
    dcfg = ProxyDataConfig(**job["data"])
    ds = make_dataset(dcfg, job["seed"])
    views = {1: ds.X, 2: second_measurement(dcfg, job["seed"])}
    ctx = ds.U[:, 1:].astype(float)
    d, H = ds.X.shape[1], ds.H
    bank = oracle_bank(ds.truth)
    pk = {p: () for p in itertools.combinations(range(d), 2)}
    providers = {"none": None, "oracle": BlockProvider(d, {(): H}, pk)}
    for p in cfg["proxies"]:
        providers[spec_label(p)] = get_blocks(p, ds, dcfg, job["seed"], cfg.get("model_seed", 0), cache)
    rows = []
    for lab, bp in providers.items():
        for view, X in views.items():
            arms = {"native": bp}
            if bp is not None and lab != "oracle":
                for arm, B in (("reflected", H), ("reflected_nl", polynomial_basis(H))):
                    if arm == "reflected_nl" and dcfg.mechanism == "linear":
                        continue
                    cpl = Coupler(X, B, ctx, seed=job["seed"])
                    arms[arm] = bp.map(lambda k, Z, cpl=cpl: cpl(Z, -1.0))
            for (arm, b), test in itertools.product(arms.items(), cfg["tests"]):
                dep = _decide(CITester(X, b, method=test, extra=ctx), bank, alpha)
                r = dict(proxy=lab, view=view, arm=arm, test=test, bank_error=float((dep != bank.truth_dep).mean()))
                r.update({f"bank_dep_{c}": float(dep[(bank.cls == c).to_numpy()].mean()) for c in "TCO"})
                if cfg.get("graphs", True):
                    adj, _, sec = run_pc(X, b, ctx, test=test, alpha=alpha, max_k=max_k)
                    r.update(seconds=sec, **_scores(ds.truth, adj))
                rows.append(r)
    return dict(graphs=pd.DataFrame(rows))


# ----------------------------------------------------------------------------
# study 4: wrong target or wrong calibration?
# ----------------------------------------------------------------------------
def null_job(job: dict, cfg: dict, cache: Path) -> Tables:
    """Per frozen query and arm, over ``reps`` fresh samples with everything refitted: mean and sd of the Fisher
    statistic z = sqrt(dof) atanh(rho). mean(z) / sqrt(dof) estimates the population target (0 for a valid proxy);
    sd(z) = 1 for a calibrated test."""
    w = job["world"]
    W = pure_child_world(w["c"], job["seed"]) if w["kind"] == "pure_child" else linear_world(
        w.get("d", 30), w.get("q", 3), w["c"], w.get("degree", 2.0), seed=job["seed"])
    bank = oracle_bank(W.truth)
    n, alpha = w["n"], cfg.get("alpha", 0.01)
    U0 = np.zeros((n, 0), np.float32)
    X_ref, H_ref = W.sample(200_000, np.random.default_rng([job["seed"], 1]))
    out = []
    for p in cfg["proxies"]:
        reps = cfg["reps_neural"] if p["kind"] in NEURAL else cfg["reps"]
        stat: Dict[str, List[np.ndarray]] = {}
        for r in range(reps):
            X, H = W.sample(n, np.random.default_rng([job["seed"], 2, r]))
            if p["kind"] == "exact":
                bp = linear_posterior(X, X_ref, H_ref, p.get("encoder", "insample"))
            else:
                bp = materialise(build_proxy(ProxySpec(**{**p, "k": W.q}), X, U0, H, seed=r))
            for arm in cfg.get("arms", list(ARMS)):
                if arm == "calibrated" and not bp.pair_dependent:
                    continue
                b2, corr = (bp.draw(r), "none") if arm == "draw" else (bp, ARMS[arm])
                t = CITester(X, b2, correction=corr)
                stat.setdefault(arm, []).append(np.array(
                    [np.arctanh(t.partial_corr(i, j, S)) * np.sqrt(n - len(S) - W.q - 3)
                     for i, j, S in zip(bank.i, bank.j, bank.S)]))
        for arm, z in stat.items():
            z = np.array(z)
            dof = n - bank.S.map(len).to_numpy() - W.q - 3
            out.append(pd.DataFrame(dict(proxy=spec_label(p), arm=arm, i=bank.i, j=bank.j, cls=bank.cls,
                                         target=np.tanh(z.mean(0) / np.sqrt(dof)), z_mean=z.mean(0),
                                         z_sd=z.std(0, ddof=1), reject=(np.abs(z) > 2.5758).mean(0), reps=len(z))))
    return dict(null=pd.concat(out))


# ----------------------------------------------------------------------------
# study 5: the pair's own tests, or the search?
# ----------------------------------------------------------------------------
def swap_job(job: dict, cfg: dict, cache: Path) -> Tables:
    """For a stratified sample of pairs: is the edge there with the native proxy, with the reflected one, with only
    this pair reflected (``edge_own``: effect of its own tests) and with every other pair reflected (``edge_rest``:
    effect of the search)?"""
    alpha, max_k = cfg.get("alpha", 0.01), cfg.get("max_k", 3)
    dcfg = ProxyDataConfig(**job["data"])
    ds = make_dataset(dcfg, job["seed"])
    ctx = ds.U[:, 1:].astype(float)
    bank, rng = oracle_bank(ds.truth), np.random.default_rng([job["seed"], 77])
    pairs = [(int(i), int(j), c) for c in "TCO" for i, j in bank.loc[bank.cls == c, ["i", "j"]].to_numpy()[
        rng.permutation(int((bank.cls == c).sum()))[:cfg.get("pairs_per_class", 15)]]]
    cpl = Coupler(ds.X, ds.H, ctx, seed=job["seed"])
    rows = []
    for p in cfg["proxies"]:
        nat = get_blocks(p, ds, dcfg, job["seed"], cfg.get("model_seed", 0), cache).map(lambda k, Z: Z)
        ref = nat.map(lambda k, Z: cpl(Z, -1.0))
        a, b = (run_pc(ds.X, x, ctx, alpha=alpha, max_k=max_k)[0] for x in (nat, ref))
        for i, j, c in pairs:
            own, rest = (run_pc(ds.X, hybrid(x, y, [(i, j)]), ctx, alpha=alpha, max_k=max_k)[0]
                         for x, y in ((nat, ref), (ref, nat)))
            rows.append(dict(proxy=spec_label(p), i=i, j=j, cls=c, edge_native=a[i, j], edge_reflected=b[i, j],
                             edge_own=own[i, j], edge_rest=rest[i, j]))
    return dict(swap=pd.DataFrame(rows))


# ----------------------------------------------------------------------------
# study 6: unmodified encoders with matching scores
# ----------------------------------------------------------------------------
def natural_job(job: dict, cfg: dict, cache: Path) -> Tables:
    """Every pair of trained encoders of one world (kinds x model seeds, same input): difference of the two scores and
    distance of the graphs. Matching is applied in the analysis, so its tolerance can be varied."""
    alpha, max_k = cfg.get("alpha", 0.01), cfg.get("max_k", 3)
    dcfg = ProxyDataConfig(**job["data"])
    ds = make_dataset(dcfg, job["seed"])
    ctx = ds.U[:, 1:].astype(float)
    cpl, bank, enc = Coupler(ds.X, ds.H, ctx, seed=job["seed"]), oracle_bank(ds.truth), []
    ij = list(zip(bank.i.astype(int), bank.j.astype(int)))
    for p in cfg["proxies"]:
        for m in range(cfg.get("model_seeds", 3) if p["kind"] in NEURAL else 1):
            bp = get_blocks(p, ds, dcfg, job["seed"], model_seed=m, cache=cache)
            leak = np.array([cpl.leakage(bp.get(bp.pair_key(*x)), [x])[0] for x in ij]) if bp.pair_dependent \
                else cpl.leakage(bp.get(()))
            adj = run_pc(ds.X, bp.map(lambda k, Z: Z), ctx, alpha=alpha, max_k=max_k)[0]
            enc.append(dict(proxy=spec_label(p), model_seed=m, adj=adj, leak=leak,
                            r2=float(np.mean([cpl.recovery_r2(Z, ds.H) for Z in bp.blocks.values()])),
                            f1=scoring.skeleton_scores(ds.truth, adj)["skel_f1"]))
    rows = [dict(proxy_a=a["proxy"], seed_a=a["model_seed"], proxy_b=b["proxy"], seed_b=b["model_seed"], r2_a=a["r2"],
                 r2_b=b["r2"], leak_a=a["leak"].mean(), leak_b=b["leak"].mean(),
                 leak_gap_pairwise=np.abs(a["leak"] - b["leak"]).mean(), f1_a=a["f1"], f1_b=b["f1"],
                 jaccard=scoring.jaccard_distance(a["adj"], b["adj"]))
            for a, b in itertools.combinations(enc, 2) if a["proxy"].split("|")[1] == b["proxy"].split("|")[1]]
    return dict(natural=pd.DataFrame(rows))


STUDIES = dict(signed=signed_job, corrections=corrections_job, second_view=second_view_job, null=null_job,
               swap=swap_job, natural=natural_job)


# ----------------------------------------------------------------------------
# runner
# ----------------------------------------------------------------------------
def load_study(path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    if cfg.get("study") not in STUDIES:
        raise ValueError(f"study must be one of {sorted(STUDIES)}")
    return cfg


def _seed_list(v) -> List[int]:
    return list(range(v)) if isinstance(v, int) else [int(s) for s in v]


def expand_study(cfg: dict, seeds=None) -> List[dict]:
    seeds = _seed_list(cfg["seeds"] if seeds is None else seeds)
    jobs = []
    if cfg["study"] == "null":
        for w, s in itertools.product(cfg["worlds"], seeds):
            jobs.append(dict(job_id=f"{w['kind']}_c{w['c']}_n{w['n']}_s{s}", seed=s, world=w))
        return jobs
    known = {f.name for f in fields(ProxyDataConfig)}
    for blk in cfg["data"]:
        grid = {k: v for k, v in blk.items() if isinstance(v, list)}
        fixed = {**cfg.get("fixed", {}), **{k: v for k, v in blk.items() if k not in grid}}
        if (set(grid) | set(fixed)) - known - {"cell"}:
            raise ValueError(f"unknown data fields {sorted((set(grid) | set(fixed)) - known - {'cell'})}")
        for vals in itertools.product(*grid.values()):
            data = {**fixed, **dict(zip(grid, vals))}
            cell = data.pop("cell", "main")
            c = ProxyDataConfig(**data)
            c.validate()
            for s in seeds:
                jobs.append(dict(job_id=f"{cell}__{world_id(c, s)}_e{c.n_used}", seed=s, cell=cell, data=c.to_dict()))
    return jobs


def _worker(args):
    job, cfg, out = args
    import warnings
    warnings.filterwarnings("ignore")
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    out, t0 = Path(out), time.time()
    try:
        tables = STUDIES[cfg["study"]](job, cfg, out / "blocks")
        data = job.get("data") or job["world"]
        ident = dict(job_id=job["job_id"], cell=job.get("cell", data.get("kind", "main")), seed=job["seed"],
                     c=data.get("hidden_children", data.get("c")), n=data.get("n_eval") or data.get("n_samples")
                     or data.get("n"), degree=data.get("expected_degree", data.get("degree", 0)),
                     mechanism=data.get("mechanism", "linear"), graph=data.get("graph", "er"))
        tmp = out / "parts" / f".{job['job_id']}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        for name, df in tables.items():
            for m, (k, v) in enumerate(ident.items()):
                df.insert(m, k, v)
            df.to_csv(tmp / f"{name}.csv.gz", index=False)
        os.replace(tmp, out / "parts" / job["job_id"])
        return job["job_id"], None, time.time() - t0
    except Exception:
        (out / "errors").mkdir(parents=True, exist_ok=True)
        (out / "errors" / f"{job['job_id']}.txt").write_text(traceback.format_exc())
        return job["job_id"], "error", time.time() - t0


def run_study(config, out, workers: int = 1, seeds=None, verbose: bool = True) -> int:
    """Run or resume a study; returns the number of failed jobs."""
    cfg = config if isinstance(config, dict) else load_study(config)
    out = Path(out)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    old, txt = out / "config.yaml", yaml.safe_dump({k: v for k, v in cfg.items() if k != "seeds"}, sort_keys=True)
    if old.exists() and old.read_text() != txt:
        raise ValueError(f"{out} holds results of another configuration; use a new --out")
    old.write_text(txt)
    jobs = expand_study(cfg, seeds)
    todo = [j for j in jobs if not (out / "parts" / j["job_id"]).exists()]
    if verbose:
        print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} done, running {len(todo)} on {workers} worker(s)", flush=True)
    args, failed = [(j, cfg, str(out)) for j in todo], 0

    def report(m, r):
        if verbose:
            print(f"{time.strftime('%H:%M:%S')} [{m}/{len(args)}] {r[0]} {r[2]:.0f}s{' ERROR' if r[1] else ''}", flush=True)
        return r[1] is not None
    if workers > 1 and len(args) > 1:
        from multiprocessing import get_context
        with get_context("spawn").Pool(min(workers, len(args))) as pool:
            for m, r in enumerate(pool.imap_unordered(_worker, args), 1):
                failed += report(m, r)
    else:
        for m, a in enumerate(args, 1):
            failed += report(m, _worker(a))
    return failed


def load_tables(out) -> Tables:
    """All finished jobs of a study folder, concatenated by table."""
    acc: Dict[str, List[pd.DataFrame]] = {}
    for f in sorted((Path(out) / "parts").glob("[!.]*/*.csv.gz")):
        acc.setdefault(f.name[:-7], []).append(pd.read_csv(f, low_memory=False))
    return {k: pd.concat(v, ignore_index=True) for k, v in acc.items()}
