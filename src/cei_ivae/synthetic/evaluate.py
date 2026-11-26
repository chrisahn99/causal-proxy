"""
Evaluation of graph-corpus runs on generic synthetic data (:mod:`cei_ivae.synthetic.scm`).

The graph-corpus pipeline never sees the truth. This module scores its outputs afterwards.

Graph targets (all over the observed nodes; ``est`` is a CPDAG-style adjacency, see :mod:`cei_ivae.metrics`)
    ``dag_*``   the full DAG restricted to the observed nodes (direct edges only);
    ``proj_*``  the latent projection (ADMG): its directed part ``D`` holds the direct causal relations
                between observed nodes, including those mediated by hidden nodes. **Headline target.**
                Pairs that are only bidirected (hidden confounding, no causal relation) are the
                "confounded pairs" that a good method should leave unlinked;
    ``mag_*``   the MAG skeleton: pairs that no set of observed nodes can separate. This is the best
                any method on the observed nodes alone (e.g. FCI) can reach.

Latent targets: the values H of the masked nodes (MCC, subspace R^2 in both directions, footprints
against the observed nodes each hidden node reaches through hidden-only paths).

Reference baselines per (dataset, alpha): naive PC on X, FCI on X, PC on [H, X] with and without
tiers, noisy oracles [H + noise, X] (corr 0.99 / 0.95 / 0.9), the best linear function of X for H
(``oracle_xproj``: a perfect linear encoder), and a stable-PC skeleton that always
conditions on H (``oracle_always``).
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import norm

from ..causal import CausalConfig, discover
from ..metrics import correlation_matrix, skeleton
from ..failure_modes.datasets import DatasetSpec, load_dataset
from ..failure_modes.store import CorpusStore, load_graph
from ..failure_modes.strategies import candidate_labels, resolve_max_k, score_hetero
from .graphs import hidden_reach


# ----------------------------------------------------------------------------
# Ground truth
# ----------------------------------------------------------------------------
class Truth:
    """Ground truth of one generic synthetic dataset, aligned on observed-variable names."""

    def __init__(self, npz_path: str | Path):
        f = np.load(npz_path, allow_pickle=False)
        self._set([str(c) for c in f["observed_names"]], [str(c) for c in f["hidden_names"]],
                  f["A"], f["hidden_idx"], f["D"], f["B"], f["mag"], f["H"], f["env"],
                  json.loads(str(f["config"])))

    @classmethod
    def from_dataset(cls, ds) -> "Truth":
        """Truth of an in-memory :class:`~cei_ivae.synthetic.scm.SyntheticDataset` (nothing on disk)."""
        t = object.__new__(cls)
        t._set(list(ds.observed_names), list(ds.hidden_names), ds.A, ds.hidden_idx, ds.D, ds.B, ds.mag,
               ds.H, ds.env, ds.config.to_dict())
        return t

    def _set(self, names, hidden_names, A, hid, D, B, mag, H, env, config):
        self.names: List[str] = list(names)
        self.hidden_names: List[str] = list(hidden_names)
        A, hid = np.asarray(A).astype(int), np.asarray(hid).astype(int)
        p = len(self.names)
        self.A, self.hidden_idx = A, hid
        self.dag = A[:p, :p]                       # observed nodes come first in A
        self.D, self.B, self.mag = np.asarray(D).astype(int), np.asarray(B).astype(int), np.asarray(mag).astype(int)
        self.H, self.env = np.asarray(H), np.asarray(env)
        R = hidden_reach(A, hid)
        self.hidden_children = R[np.ix_(hid, np.arange(p))]       # (K, p): observed nodes each H reaches
        self.config = config
        self._finish()

    def _finish(self):
        proj = skeleton(self.D)
        self.confounded = ((self.B > 0) & (proj == 0)).astype(int)  # bidirected-only pairs

    def align(self, names: List[str]) -> "Truth":
        idx = [self.names.index(n) for n in names]
        t = object.__new__(Truth)
        t.__dict__.update(self.__dict__)
        t.names = list(names)
        for k in ("dag", "D", "B", "mag"):
            setattr(t, k, getattr(self, k)[np.ix_(idx, idx)])
        t.hidden_children = self.hidden_children[:, idx]
        t._finish()
        return t


# ----------------------------------------------------------------------------
# Graph scores
# ----------------------------------------------------------------------------
def _prf(st: np.ndarray, se: np.ndarray) -> Tuple[int, int, int, float, float, float]:
    tp = int((st & se).sum()); fp = int((~st & se).sum()); fn = int((st & ~se).sum())
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return tp, fp, fn, prec, rec, f1


def _orient(true_dir: np.ndarray, est: np.ndarray) -> Tuple[int, int, int]:
    """(correct, reversed, undirected) over pairs adjacent in both ``true_dir`` and ``est``."""
    c = r = u = 0
    ts = skeleton(true_dir)
    for i, j in zip(*np.triu_indices(len(est), 1)):
        if ts[i, j] and (est[i, j] or est[j, i]):
            e = (est[i, j], est[j, i]); t = (true_dir[i, j], true_dir[j, i])
            if e == (1, 1):
                u += 1
            elif e == t or (t == (1, 1)):
                c += 1
            else:
                r += 1
    return c, r, u


def graph_scores(truth: Truth, est: np.ndarray, oriented: bool = True) -> Dict[str, float]:
    """Scores of the observed graph ``est`` (aligned with ``truth.names``) against the three targets."""
    p = len(truth.names)
    iu = np.triu_indices(p, 1)
    se = skeleton(est)[iu].astype(bool)
    out: Dict[str, float] = dict(n_est_edges=int(se.sum()))
    for tag, T in (("proj", truth.D), ("dag", truth.dag)):
        st = skeleton(T)[iu].astype(bool)
        tp, fp, fn, prec, rec, f1 = _prf(st, se)
        c, r, u = _orient(T, est) if oriented else (np.nan, np.nan, np.nan)
        out.update({f"{tag}_n_true": int(st.sum()), f"{tag}_tp": tp, f"{tag}_fp": fp, f"{tag}_fn": fn,
                    f"{tag}_precision": prec, f"{tag}_recall": rec, f"{tag}_f1": f1,
                    f"{tag}_orient_correct": c, f"{tag}_orient_reversed": r, f"{tag}_orient_undirected": u,
                    f"{tag}_orient_acc": (c / tp if tp and oriented else np.nan),
                    f"{tag}_shd": (fp + fn + r + u) if oriented else fp + fn})
    sm = truth.mag[iu].astype(bool)
    _, _, _, prec, rec, f1 = _prf(sm, se)
    out.update(mag_n_true=int(sm.sum()), mag_precision=prec, mag_recall=rec, mag_f1=f1)
    conf = truth.confounded[iu].astype(bool)
    proj = skeleton(truth.D)[iu].astype(bool)
    out.update(
        n_confounded_pairs=int(conf.sum()),
        spurious_confounded=int((se & conf).sum()),
        spurious_other=int((se & ~proj & ~conf).sum()),
        frac_confounded_pairs_linked=float((se & conf).sum() / conf.sum()) if conf.sum() else np.nan,
    )
    return out


# ----------------------------------------------------------------------------
# Latent scores
# ----------------------------------------------------------------------------
def _r2(target: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xc = np.column_stack([X, np.ones(len(X))])
    res = target - Xc @ np.linalg.lstsq(Xc, target, rcond=None)[0]
    return 1 - res.var(0) / np.maximum(target.var(0), 1e-12)


def latent_scores(truth: Truth, Z: Optional[np.ndarray], full_adj: Optional[np.ndarray] = None,
                  latent_names: Optional[List[str]] = None, all_names: Optional[List[str]] = None) -> Dict[str, float]:
    """Recovery of the masked nodes H by the latents Z."""
    H = truth.H
    if Z is None or Z.shape[1] == 0 or H.shape[1] == 0:
        return {}
    cc = correlation_matrix(H, Z)
    r, c = linear_sum_assignment(-cc)
    out = dict(
        mcc=float(cc[r, c].mean()), mcc_spearman=float(correlation_matrix(H, Z, "spearman")[r, c].mean()),
        h_coverage=float(cc.max(1).mean()), z_purity=float(cc.max(0).mean()),
        span_r2=float(_r2(H, Z).mean()), span_r2_min=float(_r2(H, Z).min()),   # H explained by all of Z
        z_from_h_r2=float(_r2(Z, H).mean()),                                    # Z explained by all of H
        max_abs_corr_hidden=float(np.abs(np.corrcoef(H, rowvar=False)[np.triu_indices(H.shape[1], 1)]).max())
        if H.shape[1] > 1 else 0.0,
    )
    if full_adj is not None:
        obs_idx = [all_names.index(n) for n in truth.names]
        tp = fp = fn = 0
        for h, z in zip(r, c):
            zi = all_names.index(latent_names[z])
            nb = np.array([full_adj[zi, j] or full_adj[j, zi] for j in obs_idx], dtype=bool)
            tru = truth.hidden_children[h].astype(bool)
            tp += int((nb & tru).sum()); fp += int((nb & ~tru).sum()); fn += int((~nb & tru).sum())
        prec = tp / (tp + fp) if tp + fp else np.nan
        rec = tp / (tp + fn) if tp + fn else np.nan
        out.update(footprint_precision=prec, footprint_recall=rec,
                   footprint_f1=(2 * prec * rec / (prec + rec)) if tp else 0.0)
    return out


# ----------------------------------------------------------------------------
# Skeleton PC that always conditions on a latent block (reference: oracle_always)
# ----------------------------------------------------------------------------
def _fisher_p(C: np.ndarray, i: int, j: int, S, n: int, k_extra: int) -> float:
    idx = [i, j, *S] + list(range(C.shape[0] - k_extra, C.shape[0]))
    P = np.linalg.pinv(C[np.ix_(idx, idx)])
    r = np.clip(-P[0, 1] / np.sqrt(P[0, 0] * P[1, 1]), -0.999999, 0.999999)
    dof = max(n - (len(idx) - 2) - 3, 1)
    return float(2 * (1 - norm.cdf(abs(0.5 * np.sqrt(dof) * np.log((1 + r) / (1 - r))))))


def skeleton_pc_always(X: np.ndarray, L: Optional[np.ndarray], alpha: float = 0.01,
                       max_k: Optional[int] = None) -> np.ndarray:
    """Stable PC skeleton (Fisher-z) on X where every test also conditions on all columns of L."""
    p = X.shape[1]
    k_extra = 0 if L is None else L.shape[1]
    M = X if L is None else np.column_stack([X, L])
    C = np.cov(M, rowvar=False)
    adj = ~np.eye(p, dtype=bool)
    level = 0
    while True:
        snap, any_test = adj.copy(), False
        for i in range(p):
            for j in range(p):
                if i == j or not adj[i, j]:
                    continue
                nb = [k for k in np.flatnonzero(snap[i]) if k != j]
                if len(nb) < level:
                    continue
                any_test = True
                for S in itertools.combinations(nb, level):
                    if _fisher_p(C, i, j, S, len(X), k_extra) > alpha:
                        adj[i, j] = adj[j, i] = False
                        break
        level += 1
        if not any_test or (max_k is not None and level > max_k):
            break
    return adj.astype(int)


# ----------------------------------------------------------------------------
# Baselines
# ----------------------------------------------------------------------------
def run_fci(X: np.ndarray, names: List[str], alpha: float, depth: int = -1) -> np.ndarray:
    """FCI (Fisher-z) on X; returns the symmetric skeleton of its PAG."""
    import contextlib
    import io
    from causallearn.search.ConstraintBased.FCI import fci
    with contextlib.redirect_stdout(io.StringIO()):
        G, _ = fci(X, "fisherz", float(alpha), depth=int(depth), verbose=False, show_progress=False,
                   node_names=names)
    return ((G.graph != 0) | (G.graph.T != 0)).astype(int)


def xproj(X: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Best linear function of X for H (in-sample OLS fitted values): what a perfect linear encoder
    of q(z | x) could deliver. Unlike H + noise, it is a deterministic function of X."""
    Xc = np.c_[np.ones(len(X)), X]
    return Xc @ np.linalg.lstsq(Xc, H, rcond=None)[0]


def xproj_baselines(ds, truth: Truth, alphas: List[float]) -> List[dict]:
    """Only the ``oracle_xproj`` rows (to add them to an already evaluated corpus)."""
    X, H = ds.X, truth.H
    if H.shape[1] == 0:
        return []
    p, K = len(ds.observed), H.shape[1]
    hn = [f"H{i + 1}" for i in range(K)]
    rows = []
    for alpha in map(float, alphas):
        cfg = CausalConfig(alpha=alpha, indep_test="fisherz", use_tiers=True, max_k=resolve_max_k("auto", p + K))
        est = discover(X, ds.observed, xproj(X, H), hn, mode="augmented", config=cfg).feature_graph.adj
        rows.append(dict(method="oracle_xproj", alpha=alpha, **graph_scores(truth, est, oriented=True)))
    return rows


class MethodTimeout(BaseException):  # not swallowed by library `except Exception`
    pass


def _capped(fn, seconds: Optional[float]):
    """Run ``fn()``; return None if it takes longer than ``seconds`` (SIGALRM, main thread only)."""
    if not seconds:
        return fn()
    import signal

    def handler(signum, frame):
        raise MethodTimeout()
    old = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        return fn()
    except MethodTimeout:
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def baselines(ds, truth: Truth, alphas: List[float], with_fci: bool = True,
              method_timeout: Optional[float] = None) -> List[dict]:
    """Reference methods per alpha. With ``method_timeout`` (seconds), a method that runs longer is
    recorded with ``timeout=True`` and no scores instead of blocking the evaluation."""
    rows = []
    X, H = ds.X, truth.H
    K, p = H.shape[1], len(ds.observed)
    max_k = resolve_max_k("auto", p + K)
    rng = np.random.default_rng(0)
    noisy = []
    for r in (0.99, 0.95, 0.9):
        noisy.append((f"oracle_r{r}", H + H.std(0) * np.sqrt(1 / r ** 2 - 1) * rng.standard_normal(H.shape)))
    hn = [f"H{i + 1}" for i in range(K)]
    for alpha in map(float, alphas):
        def aug(L, tiers):
            cfg = CausalConfig(alpha=alpha, indep_test="fisherz", use_tiers=tiers, max_k=max_k)
            return discover(X, ds.observed, L, hn[:L.shape[1]], mode="augmented", config=cfg).feature_graph.adj
        cfg0 = CausalConfig(alpha=alpha, indep_test="fisherz", max_k=resolve_max_k("auto", p))
        sets = [("naive", lambda: discover(X, ds.observed, mode="observed", config=cfg0).feature_graph.adj, True)]
        if K:
            sets += [("oracle", lambda: aug(H, False), True), ("oracle_tiers", lambda: aug(H, True), True)]
            sets += [(m, (lambda L=L: aug(L, True)), True) for m, L in noisy]
            sets += [("oracle_xproj", lambda: aug(xproj(X, H), True), True)]
            sets += [("oracle_always", lambda: skeleton_pc_always(X, H, alpha, resolve_max_k("auto", p)), False)]
        if with_fci:
            sets += [("fci", lambda: run_fci(X, ds.observed, alpha, depth=-1 if max_k is None else max_k), False)]
        for method, fn, oriented in sets:
            import time
            t0 = time.time()
            est = _capped(fn, method_timeout)
            row = dict(method=method, alpha=alpha, seconds=round(time.time() - t0, 2), timeout=est is None)
            if est is not None:
                row.update(graph_scores(truth, est, oriented=oriented))
            rows.append(row)
    return rows


# ----------------------------------------------------------------------------
# No-truth signals
# ----------------------------------------------------------------------------
def eta2(z: np.ndarray, labels: np.ndarray) -> float:
    tot = z.var()
    if tot <= 0:
        return 0.0
    return float(pd.Series(z).groupby(labels).transform("mean").to_numpy().var() / tot)


def uz_signals(Z: Optional[np.ndarray], labels: Optional[np.ndarray], prefix: str) -> Dict[str, float]:
    keys = ("eta2_mean", "eta2_max", "hetero", "hetero_min")
    if Z is None or Z.shape[1] == 0 or labels is None or len(np.unique(labels)) < 2:
        return {f"{prefix}_{k}": np.nan for k in keys}
    e = [eta2(Z[:, j], labels) for j in range(Z.shape[1])]
    h = [score_hetero(Z[:, [j]], labels) for j in range(Z.shape[1])]
    return {f"{prefix}_eta2_mean": float(np.mean(e)), f"{prefix}_eta2_max": float(np.max(e)),
            f"{prefix}_hetero": float(np.mean(h)), f"{prefix}_hetero_min": float(np.min(h))}


# ----------------------------------------------------------------------------
# Corpus evaluation
# ----------------------------------------------------------------------------
def evaluate_dataset(root: str | Path, dataset_id: str, grp: pd.DataFrame, with_baselines: bool = True,
                     with_fci: bool = True, method_timeout: Optional[float] = None) -> Tuple[List[dict], List[dict]]:
    root = Path(root)
    card = json.loads((root / "datasets" / f"{dataset_id}.json").read_text())
    gt = (card.get("ground_truth") or {}).get("path")
    if not gt or not str(gt).endswith("_truth.npz"):
        return [], []
    spec = DatasetSpec.from_dict(card["spec"])
    ds = load_dataset(spec)
    truth = Truth(spec.ground_truth).align(ds.observed)
    base_rows = []
    if with_baselines:
        base_rows = [dict(dataset_id=dataset_id, dataset_name=card["name"], **b)
                     for b in baselines(ds, truth, sorted(grp.alpha.unique()), with_fci, method_timeout)]
    rows = []
    for _, r in grp.iterrows():
        run_dir = root / r.run_dir
        meta = json.loads((run_dir / "meta.json").read_text())
        g_full = load_graph(run_dir)
        row = dict(r)
        row.update(graph_scores(truth, g_full.subgraph(ds.observed).adj))
        lat = meta["resolved"]["latent_names"]
        Z = np.load(run_dir / "latents.npz")["Z"] if (run_dir / "latents.npz").exists() else None
        row.update(latent_scores(truth, Z, g_full.adj, lat, g_full.names))
        own_cols = [c for c in meta["resolved"]["aux_columns"] if ds.aux_types.get(c) == "categorical"]
        own = (pd.Series(["|".join(map(str, t)) for t in zip(*[candidate_labels(ds, c) for c in own_cols])])
               .factorize()[0] if own_cols else None)
        row.update(uz_signals(Z, own, "uz_own"))
        row.update(uz_signals(Z, truth.env, "uz_env"))
        d = meta["diagnostics"]
        row.update(max_abs_latent_corr=d["ivae"].get("max_abs_latent_corr"),
                   frac_undirected=meta["graph"]["n_undirected"] / max(meta["graph"]["n_edges"], 1),
                   latent_children_mean=meta["graph"]["n_edges_latent"] / max(len(lat), 1))
        rows.append(row)
    return rows, base_rows


def _job(args):
    import pickle
    import time
    import warnings
    warnings.filterwarnings("ignore")
    root, did, grp, wb, wf, timeout, parts = args
    t0 = time.time()
    try:
        res, err = evaluate_dataset(root, did, grp, wb, wf, timeout), None
    except Exception as e:  # keep going, report the dataset
        res, err = ([], []), f"{type(e).__name__}: {e}"
    if parts is not None and err is None:
        tmp = Path(parts) / f".{did}.pkl.tmp"
        with open(tmp, "wb") as f:
            pickle.dump(res, f)
        tmp.replace(Path(parts) / f"{did}.pkl")          # atomic: a part is either complete or absent
    return did, res, err, time.time() - t0


def evaluate_corpus(root: str | Path, with_baselines: bool = True, with_fci: bool = True, workers: int = 1,
                    verbose: bool = True, method_timeout: Optional[float] = None,
                    checkpoint_dir: Optional[str | Path] = None,
                    collect_only: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Score every ``ok`` run of a corpus built from :mod:`cei_ivae.synthetic` datasets.

    ``checkpoint_dir``: each finished dataset is written there as ``<dataset_id>.pkl`` and datasets already
    present are loaded instead of recomputed, so an interrupted evaluation resumes where it stopped.
    Datasets run from the smallest (observed nodes x samples) to the largest.
    ``method_timeout``: per reference method and dataset, in seconds (see :func:`baselines`).
    ``collect_only``: only assemble the checkpointed datasets (partial results), compute nothing."""
    import pickle
    import sys
    led = CorpusStore(root).ledger()
    led = led[led.status == "ok"]
    parts = None
    done = {}
    if checkpoint_dir is not None:
        parts = Path(checkpoint_dir)
        parts.mkdir(parents=True, exist_ok=True)
        for f in parts.glob("*.pkl"):
            with open(f, "rb") as fh:
                done[f.stem] = pickle.load(fh)
    size = led.groupby("dataset_id").apply(lambda g: float(g.n_observed.iloc[0]) * float(g.n_samples.iloc[0]))
    order = size.sort_values().index
    groups = dict(list(led.groupby("dataset_id")))
    jobs = [(str(root), did, groups[did], with_baselines, with_fci, method_timeout,
             None if parts is None else str(parts)) for did in order if did not in done and not collect_only]
    if verbose:
        print(f"{len(done)} datasets loaded from checkpoints, {len(jobs)} to evaluate", flush=True)
    res = [(did, r, None) for did, r in done.items()]

    def log(i, did, err, sec):
        if verbose:
            print(f"[{len(done) + i}/{len(done) + len(jobs)}] {did} {sec:.0f}s" + (f" ERROR {err}" if err else ""),
                  flush=True)
            sys.stdout.flush()
    if workers > 1 and jobs:
        from multiprocessing import get_context
        with get_context("spawn").Pool(workers) as pool:
            for i, (did, r, err, sec) in enumerate(pool.imap_unordered(_job, jobs), 1):
                res.append((did, r, err))
                log(i, did, err, sec)
    else:
        for i, j in enumerate(jobs, 1):
            did, r, err, sec = _job(j)
            res.append((did, r, err))
            log(i, did, err, sec)
    rows, base = [], []
    for did, (r, b), err in res:
        rows += r; base += b
    return pd.DataFrame(rows), pd.DataFrame(base)
