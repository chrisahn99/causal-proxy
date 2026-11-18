"""
Evaluation of a graph corpus against ground truth (synthetic data).

The graph-corpus pipeline deliberately never looks at the truth. This module is
the separate evaluation step: for every run of a corpus whose dataset card
references a ``*_ground_truth.npz`` (written by :mod:`cei_ivae.data.toy`), it
computes

**graph quality** (observed-variable subgraph vs the true microbe DAG)
    skeleton precision / recall / F1, SHD, number of spurious edges split into
    *confounded* spurious edges (pairs that share a hidden parent but are not
    adjacent: exactly what the latents are supposed to remove) and *other*
    spurious edges, missed edges, and orientation quality on the recovered true
    edges (correct / reversed / left undirected);

**latent quality** (needs ``save_latents: true``)
    MCC between the latents and the true hidden factors H (Hungarian matching on
    |corr|), and the *footprint* of each matched latent (its observed neighbours
    in the graph) compared with the true children of its hidden factor;

**candidate reliability signals** (no ground truth needed)
    u-z dependence of the latents, both for the run's own ``u`` and for the
    segmentation by all categorical candidates: the correlation ratio eta^2 of
    each latent (mean modulation) and the variance-modulation score of the
    latents (the iVAE assumption, measured on the output).

**reference baselines** per (dataset, alpha), computed here once
    ``naive``  : PC on X only;
    ``oracle`` : PC on [X, H_true] with the same tiers (best achievable with a
                 perfect representation of the hidden factors).

Graph convention: ``A[i, j] = 1, A[j, i] = 0`` means ``i -> j``; both 1 means
``i -- j``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from cei_ivae.causal import CausalConfig, discover
from cei_ivae.metrics import correlation_matrix, skeleton
from cei_ivae.failure_modes.datasets import DatasetSpec, load_dataset
from cei_ivae.failure_modes.store import CorpusStore, load_graph
from cei_ivae.failure_modes.strategies import candidate_labels, score_hetero


# ----------------------------------------------------------------------------
# Ground truth
# ----------------------------------------------------------------------------
class Truth:
    """Ground truth of a synthetic dataset, aligned on the observed-variable names."""

    def __init__(self, npz_path: str | Path):
        f = np.load(npz_path, allow_pickle=False)
        self.names: List[str] = [str(c) for c in f["feature_cols"]]
        self.dag: np.ndarray = f["adj_microbes"].astype(int)
        self.hidden_map: np.ndarray = f["adj_hidden"].astype(int)       # (n_hidden, p)
        self.H: np.ndarray = f["hidden"]
        self.segment = f["segment"] if "segment" in f else None
        skel = skeleton(self.dag)
        conf = np.zeros_like(skel)
        for k in range(self.hidden_map.shape[0]):
            ch = np.flatnonzero(self.hidden_map[k])
            for a in ch:
                for b in ch:
                    if a != b and not skel[a, b]:
                        conf[a, b] = 1
        self.confounded = conf                                           # symmetric, spurious-prone pairs

    def align(self, names: List[str]) -> "Truth":
        """Reorder to ``names`` (subset allowed, e.g. after a prevalence filter)."""
        idx = [self.names.index(n) for n in names]
        t = object.__new__(Truth)
        t.names, t.H, t.segment = list(names), self.H, self.segment
        t.dag = self.dag[np.ix_(idx, idx)]
        t.hidden_map = self.hidden_map[:, idx]
        t.confounded = self.confounded[np.ix_(idx, idx)]
        return t


# ----------------------------------------------------------------------------
# Graph metrics
# ----------------------------------------------------------------------------
def graph_scores(truth: Truth, est: np.ndarray) -> Dict[str, float]:
    """Observed-subgraph quality. ``est`` is aligned with ``truth.names``."""
    p = len(truth.names)
    iu = np.triu_indices(p, 1)
    st, se = skeleton(truth.dag)[iu], skeleton(est)[iu]
    conf = truth.confounded[iu]
    tp, fp, fn = int((st & se).sum()), int((~st.astype(bool) & se.astype(bool)).sum()), int((st & (1 - se)).sum())
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    correct = reversed_ = undirected = 0
    true_skel = skeleton(truth.dag)
    for i, j in zip(*iu):
        if true_skel[i, j] and (est[i, j] or est[j, i]):
            t = (truth.dag[i, j], truth.dag[j, i])
            e = (est[i, j], est[j, i])
            if e == (1, 1):
                undirected += 1
            elif e == t:
                correct += 1
            else:
                reversed_ += 1
    n_conf = int(conf.sum())
    spur_conf = int((se.astype(bool) & ~st.astype(bool) & conf.astype(bool)).sum())
    return dict(
        n_true_edges=int(st.sum()), n_est_edges=int(se.sum()), tp=tp,
        skel_precision=prec, skel_recall=rec, skel_f1=f1,
        shd=fp + fn + reversed_ + undirected,
        shd_norm=(fp + fn + reversed_ + undirected) / max(int(st.sum()), 1),
        spurious=fp, spurious_confounded=spur_conf, spurious_other=fp - spur_conf,
        n_confounded_pairs=n_conf, frac_confounded_pairs_linked=spur_conf / n_conf if n_conf else np.nan,
        missed=fn, orient_correct=correct, orient_reversed=reversed_, orient_undirected=undirected,
        orient_acc=correct / tp if tp else np.nan,
        exact_skeleton=float(fp == 0 and fn == 0),
    )


def latent_scores(truth: Truth, Z: np.ndarray, full_adj: np.ndarray, latent_names: List[str],
                  all_names: List[str]) -> Dict[str, float]:
    """MCC between Z and H, and footprint quality of matched latents."""
    H = truth.H
    if Z is None or Z.shape[1] == 0:
        return {}
    cc = correlation_matrix(H, Z)                                   # (n_hidden, k)
    r, c = linear_sum_assignment(-cc)
    mcc_matched = float(cc[r, c].mean())                            # over min(n_hidden, k) pairs
    best_per_h = cc.max(1)                                          # how well each H is covered
    best_per_z = cc.max(0)                                          # how H-like each latent is
    # footprint: observed neighbours of matched latent vs true children of its H
    obs_idx = [all_names.index(n) for n in truth.names]
    fp_tp = fp_fp = fp_fn = 0
    for h, z in zip(r, c):
        zi = all_names.index(latent_names[z])
        nb = np.array([full_adj[zi, j] or full_adj[j, zi] for j in obs_idx], dtype=bool)
        tru = truth.hidden_map[h].astype(bool)
        fp_tp += int((nb & tru).sum()); fp_fp += int((nb & ~tru).sum()); fp_fn += int((~nb & tru).sum())
    fprec = fp_tp / (fp_tp + fp_fp) if fp_tp + fp_fp else np.nan
    frec = fp_tp / (fp_tp + fp_fn) if fp_tp + fp_fn else np.nan
    # subspace recovery: how much of each H is linearly explained by ALL latents together.
    # Conditioning on z in PC only needs span(z) ~ span(H): rotation-invariant, unlike MCC.
    Zc = np.column_stack([Z - Z.mean(0), np.ones(len(Z))])
    coef, *_ = np.linalg.lstsq(Zc, H - H.mean(0), rcond=None)
    resid = (H - H.mean(0)) - Zc @ coef
    r2 = 1 - resid.var(0) / H.var(0)
    return dict(
        span_r2=float(r2.mean()), span_r2_min=float(r2.min()), span_r=float(np.sqrt(max(r2.mean(), 0))),
        mcc=mcc_matched,
        mcc_spearman=float(correlation_matrix(H, Z, "spearman")[r, c].mean()),
        h_coverage=float(best_per_h.mean()),                        # penalises too few latents
        h_coverage_min=float(best_per_h.min()),
        z_purity=float(best_per_z.mean()),                          # penalises junk latents
        footprint_precision=fprec, footprint_recall=frec,
        footprint_f1=(2 * fprec * frec / (fprec + frec)) if (fp_tp > 0) else 0.0,
    )


def eta2(z: np.ndarray, labels: np.ndarray) -> float:
    """Correlation ratio: share of the variance of z explained by the levels of ``labels``."""
    tot = z.var()
    if tot <= 0:
        return 0.0
    means = pd.Series(z).groupby(labels).transform("mean").to_numpy()
    return float(means.var() / tot)


def uz_signals(Z: np.ndarray, labels: Optional[np.ndarray], prefix: str) -> Dict[str, float]:
    """u-z dependence of the latents for a segmentation ``labels`` (no ground truth needed)."""
    if Z is None or labels is None or len(np.unique(labels)) < 2:
        return {f"{prefix}_eta2_mean": np.nan, f"{prefix}_eta2_max": np.nan, f"{prefix}_hetero": np.nan,
                f"{prefix}_hetero_min": np.nan}
    e = [eta2(Z[:, j], labels) for j in range(Z.shape[1])]
    het = [score_hetero(Z[:, [j]], labels) for j in range(Z.shape[1])]
    return {f"{prefix}_eta2_mean": float(np.mean(e)), f"{prefix}_eta2_max": float(np.max(e)),
            f"{prefix}_hetero": float(np.mean(het)), f"{prefix}_hetero_min": float(np.min(het))}


# ----------------------------------------------------------------------------
# Corpus evaluation
# ----------------------------------------------------------------------------
def _segment_labels(ds, cols: List[str]) -> Optional[np.ndarray]:
    if not cols:
        return None
    labs = [candidate_labels(ds, c) for c in cols]
    return pd.Series(["|".join(map(str, t)) for t in zip(*labs)]).factorize()[0]


def baselines(ds, truth: Truth, alphas: List[float]) -> List[dict]:
    """Naive (PC on X) and oracle (PC on [X, H]) graphs for each alpha."""
    rows = []
    p_plus_k = len(ds.observed) + truth.H.shape[1]
    max_k = None if p_plus_k <= 20 else (3 if p_plus_k <= 50 else 2)   # same rule as max_k: auto
    # noisy oracles: H + independent noise with corr(H_noisy, H) = r, i.e. a proxy as good as an
    # iVAE with MCC = r but *independent of X given H* (separates proxy noise from z = g(X))
    rng = np.random.default_rng(0)
    noisy = []
    for r in (0.99, 0.95, 0.9):
        sd = truth.H.std(0) * np.sqrt(1 / r ** 2 - 1)
        noisy.append((f"oracle_r{r}", truth.H + sd * rng.standard_normal(truth.H.shape)))
    for alpha in alphas:
        for method, Z in (("naive", None), ("oracle", truth.H), *noisy):
            cfg = CausalConfig(alpha=alpha, indep_test="fisherz", use_tiers=True, max_k=max_k)
            if Z is None:
                res = discover(ds.X, ds.observed, mode="observed", config=cfg)
            else:
                names = [f"H{i + 1}" for i in range(Z.shape[1])]
                res = discover(ds.X, ds.observed, Z, names, mode="augmented", config=cfg)
            rows.append(dict(method=method, alpha=alpha, **graph_scores(truth, res.feature_graph.adj)))
    return rows


def evaluate_dataset(root: str | Path, dataset_id: str, grp: pd.DataFrame,
                     with_baselines: bool = True) -> Tuple[List[dict], List[dict]]:
    """Evaluate the ``ok`` runs ``grp`` (ledger rows) of one dataset. Returns ``(run_rows, baseline_rows)``."""
    root = Path(root)
    rows, base_rows = [], []
    card = json.loads((root / "datasets" / f"{dataset_id}.json").read_text())
    gt = (card.get("ground_truth") or {}).get("path")
    if not gt or not str(gt).endswith(".npz"):
        return rows, base_rows
    spec = DatasetSpec.from_dict(card["spec"])
    ds = load_dataset(spec)
    truth = Truth(spec.ground_truth).align(ds.observed)
    all_cands = [c for c in ds.aux_candidates if ds.aux_types[c] == "categorical"]
    lab_all = _segment_labels(ds, all_cands)
    lab_true = truth.segment
    if with_baselines:
        for b in baselines(ds, truth, sorted(grp.alpha.unique())):
            base_rows.append(dict(dataset_id=dataset_id, dataset_name=card["name"], **b))
    for _, r in grp.iterrows():
        run_dir = root / r.run_dir
        meta = json.loads((run_dir / "meta.json").read_text())
        g_full = load_graph(run_dir)
        g_obs = g_full.subgraph(ds.observed)
        row = dict(r)
        row.update(graph_scores(truth, g_obs.adj))
        lat = meta["resolved"]["latent_names"]
        Z = np.load(run_dir / "latents.npz")["Z"] if (run_dir / "latents.npz").exists() else None
        row.update(latent_scores(truth, Z, g_full.adj, lat, g_full.names))
        own = _segment_labels(ds, [c for c in meta["resolved"]["aux_columns"]
                                   if ds.aux_types.get(c) == "categorical"])
        row.update(uz_signals(Z, own, "uz_own"))
        row.update(uz_signals(Z, lab_all, "uz_all"))
        row.update(uz_signals(Z, lab_true, "uz_true"))
        d = meta["diagnostics"]
        row.update(max_abs_latent_corr=d["ivae"].get("max_abs_latent_corr"),
                   n_segments_u=d["aux"].get("n_segments"), min_segment_u=d["aux"].get("min_segment_size"),
                   frac_undirected=(meta["graph"]["n_undirected"] / max(meta["graph"]["n_edges"], 1)),
                   latent_children_mean=(meta["graph"]["n_edges_latent"] / max(len(lat), 1)))
        for k, v in ds.descriptors.items():
            row[f"desc_{k}"] = v
        rows.append(row)
    return rows, base_rows


def _evaluate_job(args):
    import warnings
    warnings.filterwarnings("ignore")
    root, dataset_id, grp, with_baselines = args
    try:
        return dataset_id, evaluate_dataset(root, dataset_id, grp, with_baselines), None
    except Exception as e:  # keep going: report the dataset
        return dataset_id, ([], []), f"{type(e).__name__}: {e}"


def evaluate_corpus(root: str | Path, with_baselines: bool = True, verbose: bool = True,
                    workers: int = 1) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate every ``ok`` run of a corpus that has a ground-truth npz.

    Returns ``(runs, base)``: one row per run (ledger columns + scores + signals)
    and one row per (dataset, alpha, baseline method). ``workers > 1`` evaluates
    datasets in parallel processes.
    """
    store = CorpusStore(root)
    ledger = store.ledger()
    ledger = ledger[ledger.status == "ok"]
    jobs = [(str(root), did, grp, with_baselines) for did, grp in ledger.groupby("dataset_id")]
    if workers > 1:
        from multiprocessing import get_context
        with get_context("spawn").Pool(workers) as pool:
            results = list(pool.imap_unordered(_evaluate_job, jobs))
    else:
        results = [_evaluate_job(j) for j in jobs]
    rows, base_rows = [], []
    for did, (r, b), err in results:
        rows += r
        base_rows += b
        if verbose:
            print(f"evaluated {did}: {len(r)} runs" + (f"  [ERROR {err}]" if err else ""))
    return pd.DataFrame(rows), pd.DataFrame(base_rows)
