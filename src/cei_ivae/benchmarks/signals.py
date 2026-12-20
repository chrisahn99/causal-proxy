"""
Reliability signals that need **no ground truth** (they can be computed on real data).

Seed agreement (the same configuration trained with different seeds):
    :func:`skeleton_jaccard`  overlap of two estimated skeletons;
    :func:`latent_agreement`  how well two latent blocks match: MCC after Hungarian matching (alignment) and
                              the mean R^2 of each block regressed on the other (same span, rotation-invariant).

u-related signals (need the run's u labels, not the truth):
    :func:`modulation_snr`     how diversely u modulates the latents' mean / variance, relative to noise
                               (an estimate of iVAE's sufficient-variability condition);
    :func:`latent_ci_given_u`  share of latent pairs still dependent given u (the iVAE prior says none);
    :func:`redundancy`         whether a latent merely copies an observed variable.

Data descriptors (:func:`data_descriptors`), one row per dataset:
    ``n``, ``p``, ``n_over_p``;
    ``r2_self_max`` / ``r2_self_mean``  R^2 of each variable regressed linearly on all the others. Close to 1
        means a variable is an almost exact linear function of the others (near-determinism), which makes
        partial correlations unstable;
    ``cond_corr``  condition number of the correlation matrix (same idea, global);
    ``nonlin_gap`` mean over variables of (random-forest CV R^2 - linear CV R^2) for predicting each variable
        from the others: > 0 when the dependencies are non-linear (a hint to use a non-linear CI test).
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..metrics import correlation_matrix, skeleton


def skeleton_jaccard(A: np.ndarray, B: np.ndarray) -> float:
    """|edges in both| / |edges in either| (1 when both graphs are empty)."""
    iu = np.triu_indices(len(A), 1)
    a, b = skeleton(A)[iu].astype(bool), skeleton(B)[iu].astype(bool)
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 1.0


def _r2(target: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xc = np.column_stack([X, np.ones(len(X))])
    res = target - Xc @ np.linalg.lstsq(Xc, target, rcond=None)[0]
    return 1 - res.var(0) / np.maximum(target.var(0), 1e-12)


def latent_agreement(Z1: np.ndarray, Z2: np.ndarray) -> Dict[str, float]:
    """Agreement of two latent blocks of the same samples (possibly different widths)."""
    if Z1.shape[1] == 0 or Z2.shape[1] == 0:
        return dict(seed_mcc=np.nan, seed_span_r2=np.nan)
    cc = correlation_matrix(Z1, Z2)
    r, c = linear_sum_assignment(-cc)
    span = 0.5 * (_r2(Z1, Z2).mean() + _r2(Z2, Z1).mean())
    return dict(seed_mcc=float(cc[r, c].mean()), seed_span_r2=float(span))


def data_descriptors(X: np.ndarray, nonlinear: bool = True, max_rows: int = 2000, seed: int = 0,
                     n_jobs: int = 1) -> Dict[str, float]:
    """Descriptors of an (n, p) data matrix; see the module docstring."""
    n, p = X.shape
    Xs = (X - X.mean(0)) / np.maximum(X.std(0), 1e-12)
    r2_self = np.array([_r2(Xs[:, [j]], np.delete(Xs, j, axis=1))[0] for j in range(p)])
    ev = np.linalg.eigvalsh(np.corrcoef(Xs, rowvar=False))
    out = dict(n=n, p=p, n_over_p=n / p, r2_self_max=float(r2_self.max()), r2_self_mean=float(r2_self.mean()),
               cond_corr=float(ev.max() / max(ev.min(), 1e-12)))
    if nonlinear:
        out["nonlin_gap"] = _nonlin_gap(Xs, max_rows, seed, n_jobs)
    return out


def _nonlin_gap(Xs: np.ndarray, max_rows: int, seed: int, n_jobs: int = 1) -> float:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import cross_val_predict

    rng = np.random.default_rng(seed)
    if len(Xs) > max_rows:
        Xs = Xs[rng.choice(len(Xs), max_rows, replace=False)]
    gaps = []
    for j in range(Xs.shape[1]):
        y, R = Xs[:, j], np.delete(Xs, j, axis=1)
        lin = cross_val_predict(LinearRegression(), R, y, cv=3)
        rf = cross_val_predict(RandomForestRegressor(n_estimators=50, min_samples_leaf=5, random_state=seed,
                                                     n_jobs=n_jobs), R, y, cv=3)
        gaps.append((1 - np.var(y - rf) / np.var(y)) - (1 - np.var(y - lin) / np.var(y)))
    return float(np.mean(gaps))


def modulation_snr(Z: np.ndarray, labels: np.ndarray, min_group: int = 10) -> Dict[str, float]:
    """How strongly u modulates the latents, relative to estimation noise (iVAE's sufficient variability).

    For each level l of u and latent i: the mean m_li and the log-variance s_li of z_i in that level. Differences
    to the first level, each divided by its standard error, form two matrices (levels-1 x k): ``L_mean``
    (mean modulation) and ``L_var`` (variance modulation; the canonical identifiable recipe). The smallest
    singular value of each, divided by sqrt(levels-1), is ~1 when the modulation is indistinguishable from
    sampling noise and grows with real, diverse modulation (a near-singular L leaves a mixing of latents
    unresolved). ``*_full`` stacks both blocks.
    """
    keys = ("lambda_min_snr_var", "lambda_min_snr_mean", "lambda_min_snr_full", "lambda_n_levels")
    if Z is None or labels is None or Z.shape[1] == 0:
        return {k: np.nan for k in keys}
    levels = [l for l in np.unique(labels) if (labels == l).sum() >= min_group]
    if len(levels) < 2:
        return {**{k: np.nan for k in keys[:3]}, "lambda_n_levels": len(levels)}
    stats = []
    for l in levels:
        z = Z[labels == l]
        n = len(z)
        stats.append((z.mean(0), np.log(z.var(0, ddof=1) + 1e-12), z.std(0, ddof=1) / np.sqrt(n),
                      np.full(Z.shape[1], np.sqrt(2.0 / (n - 1)))))
    m0, s0, se_m0, se_s0 = stats[0]
    Lm = np.array([(m - m0) / np.sqrt(se ** 2 + se_m0 ** 2) for m, _, se, _ in stats[1:]])
    Lv = np.array([(s - s0) / np.sqrt(se ** 2 + se_s0 ** 2) for _, s, _, se in stats[1:]])

    def snr(L):
        sv = np.linalg.svd(L, compute_uv=False)
        return float(sv.min() / np.sqrt(L.shape[0])) if len(sv) == min(L.shape) else np.nan

    return dict(lambda_min_snr_var=snr(Lv), lambda_min_snr_mean=snr(Lm), lambda_min_snr_full=snr(np.hstack([Lm, Lv])),
                lambda_n_levels=len(levels))


def latent_ci_given_u(Z: np.ndarray, labels: Optional[np.ndarray], alpha: float = 0.01) -> float:
    """Share of latent pairs that stay dependent given u (Fisher-z on within-level standardized latents).
    The iVAE prior assumes z_i _||_ z_j | u: a high rate signals u in the wrong causal role or latents that
    cause each other. NaN with fewer than 2 latents."""
    from scipy.stats import norm

    if Z is None or Z.shape[1] < 2:
        return np.nan
    if labels is None:
        labels = np.zeros(len(Z), dtype=int)
    R = np.zeros_like(Z, dtype=float)
    lv = np.unique(labels)
    for l in lv:
        idx = labels == l
        R[idx] = (Z[idx] - Z[idx].mean(0)) / np.maximum(Z[idx].std(0), 1e-12)
    C = np.corrcoef(R, rowvar=False)
    dof = max(len(Z) - len(lv) - 3, 1)
    rej = []
    for i in range(Z.shape[1]):
        for j in range(i + 1, Z.shape[1]):
            r = np.clip(C[i, j], -0.999999, 0.999999)
            p = 2 * (1 - norm.cdf(abs(np.sqrt(dof) * np.arctanh(r))))
            rej.append(p < alpha)
    return float(np.mean(rej))


def redundancy(Z: np.ndarray, X: np.ndarray) -> Dict[str, float]:
    """max |corr(z_l, x_j)| per latent: close to 1 means the latent copies an observed variable, which gives PC
    nothing new to condition on. Returns the max and the mean over latents."""
    if Z is None or Z.shape[1] == 0:
        return dict(redundancy_max=np.nan, redundancy_mean=np.nan)
    k = Z.shape[1]
    C = np.abs(np.corrcoef(np.column_stack([Z, X]), rowvar=False)[:k, k:])
    best = np.nan_to_num(C).max(1)
    return dict(redundancy_max=float(best.max()), redundancy_mean=float(best.mean()))


def mean_pairwise(values) -> Optional[float]:
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else np.nan
