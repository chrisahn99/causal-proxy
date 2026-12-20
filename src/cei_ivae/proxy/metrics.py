"""
Ground-truth scores for the proxy study (synthetic data only).

Graph over X (target: the latent projection over X, i.e. the X-X DAG; see
:func:`cei_ivae.synthetic.evaluate.graph_scores`)
    ``proj_f1``, ``proj_precision``, ``proj_recall``, ``proj_shd``
    ``proj_fn``               **missed edges** (true X-X edges absent from the estimate)
    ``proj_fp``               **spurious edges**, split into
    ``spurious_confounded``   spurious edges between pairs that share a hidden confounder
    ``spurious_other``        other spurious edges
    ``frac_confounded_pairs_linked``  share of confounded pairs that received an edge

Footprints (``fp_precision``, ``fp_recall``, ``fp_f1``): latent -> X edges, after matching each latent
block to H (Hungarian matching on |corr|), against the true children of each confounder.

Proxy quality (averaged over the blocks of leave-pair-out encoders)
    ``span_r2``      R^2(H | ẑ): share of the variance of H linearly explained by the whole block
                     (mean over confounders; ``span_r2_min`` for the worst one). **The quantity the
                     invariance argument says matters for the X-X graph.**
    ``z_from_h_r2``  R^2(ẑ | H): share of the block explained by H (1 - "excess" variance)
    ``mcc``, ``mcc_spearman``  mean correlation after matching (identifiability metric)

Leakage (how much ẑ depends on the tested pair beyond H)
    ``leak_edges``, ``leak_nonadj``  mean over sampled pairs of R^2(ẑ | H, X_i, X_j) - R^2(ẑ | H),
                     for true X-X edges and for non-adjacent pairs, using the block the CI test of
                     that pair conditions on.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..metrics import correlation_matrix, skeleton
from ..synthetic.evaluate import Truth, graph_scores, latent_scores
from .learners import LearnerResult


def _r2(target: np.ndarray, A: np.ndarray) -> np.ndarray:
    Ac = np.column_stack([A, np.ones(len(A))])
    res = target - Ac @ np.linalg.lstsq(Ac, target, rcond=None)[0]
    return 1 - res.var(0) / np.maximum(target.var(0), 1e-12)


def x_graph_metrics(truth: Truth, res: LearnerResult) -> Dict[str, float]:
    return graph_scores(truth, res.adj, oriented=res.oriented)


def footprint_metrics(truth: Truth, provider, res: LearnerResult) -> Dict[str, float]:
    if provider is None or provider.k == 0 or not res.footprints:
        return {}
    H = truth.H
    q, d = H.shape[1], truth.hidden_children.shape[1]
    pred = np.zeros((q, d), bool)
    extra_fp = 0
    match_cache = {}
    for j in range(d):
        key = provider.node_key(j)
        if key not in match_cache:
            cc = correlation_matrix(H, provider.get(key))
            r, c = linear_sum_assignment(-cc)
            match_cache[key] = {int(l): int(h) for h, l in zip(r, c)}
        m = match_cache[key]
        for l in res.footprints.get(j, []):
            if l in m:
                pred[m[l], j] = True
            else:
                extra_fp += 1
    true = truth.hidden_children.astype(bool)
    tp = int((pred & true).sum())
    fp = int((pred & ~true).sum()) + extra_fp
    fn = int((~pred & true).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    return dict(fp_precision=prec, fp_recall=rec, fp_f1=f1, fp_n_edges=int(pred.sum()) + extra_fp)


def proxy_metrics(truth: Truth, provider, n_pairs: int = 10, seed: int = 0) -> Dict[str, float]:
    """Latent metrics of the blocks. For pair-dependent encoders ``span_r2`` is averaged over the
    node blocks (``metric_keys``) as before; ``span_r2_pair`` (common ground) is averaged over the blocks of
    ``n_pairs`` sampled *pairs*, i.e. the blocks the CI tests actually condition on. For ``lpo_blocks`` the
    node blocks leave one feature group out and the pair blocks two, so ``span_r2`` is optimistic there
    (RQ2 audit); use ``span_r2_pair`` for R^2-matched comparisons and for the leak-free reference."""
    if provider is None or provider.k == 0:
        return {}
    rows = [latent_scores(truth, provider.get(key)) for key in provider.metric_keys()]
    keys = ("mcc", "mcc_spearman", "span_r2", "span_r2_min", "z_from_h_r2")
    out = {k: float(np.nanmean([r[k] for r in rows])) for k in keys}
    if provider.pair_dependent:
        d = provider.d
        iu = np.triu_indices(d, 1)
        pick = np.random.default_rng([seed, 11]).choice(len(iu[0]), min(n_pairs, len(iu[0])), replace=False)
        vals = [latent_scores(truth, provider.get(provider.pair_key(int(iu[0][p]), int(iu[1][p]))))["span_r2"]
                for p in pick]
        out["span_r2_pair"] = float(np.nanmean(vals))
    else:
        out["span_r2_pair"] = out["span_r2"]
    return out


def leakage(truth: Truth, X: np.ndarray, provider, n_pairs: int = 30, seed: int = 0) -> Dict[str, float]:
    if provider is None or provider.k == 0:
        return {}
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    iu = np.triu_indices(d, 1)
    true = skeleton(truth.D)[iu].astype(bool)
    H = truth.H
    out = {}
    for tag, mask in (("leak_edges", true), ("leak_nonadj", ~true)):
        cand = np.flatnonzero(mask)
        if len(cand) == 0:
            out[tag] = np.nan
            continue
        pick = rng.choice(cand, min(n_pairs, len(cand)), replace=False)
        vals = []
        for p in pick:
            i, j = int(iu[0][p]), int(iu[1][p])
            Z = provider.get(provider.pair_key(i, j))
            base = _r2(Z, H)
            full = _r2(Z, np.column_stack([H, X[:, [i, j]]]))
            vals.append(float(np.mean(full - base)))
        out[tag] = float(np.mean(vals))
    return out
