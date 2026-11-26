"""
Ground-truth-free diagnostics: signals that can be computed on real data, and whose ability to
*predict* when augmentation helps is what RQ4 evaluates. None of them uses H or the true graph.

``spectrum``       residual-confounding spectrum. Each X_j is regressed (linear, 2-fold out-of-fold)
                   on the block that excludes X_j; the eigenvalues of the correlation matrix of the
                   residuals are compared with the Marchenko-Pastur edge (1 + sqrt(d / n))^2.
                   Keys: ``spec_top1`` (largest eigenvalue), ``spec_n_spikes`` (eigenvalues above the
                   edge), ``spec_excess`` (sum of the excess above the edge). The same three numbers
                   on X itself (no proxy) are ``*_naive``.
``copy``           copy-latent check: ``copy_r2_max`` = max over latents and observed variables of
                   corr(ẑ_l, X_j)^2 (a latent that nearly copies one variable deletes its edges);
                   ``copy_r2_mean`` = mean over latents of the max over variables.
``factorization``  are the latents independent given u, as the iVAE prior assumes?
                   ``fact_abs_corr`` = mean |corr(ẑ_a, ẑ_b)| within levels of u;
                   ``fact_reject_rate`` = share of latent pairs whose within-u partial correlation is
                   rejected at 1%.
``ux``             does u still predict X once ẑ is conditioned on? Share of X_j whose residual given
                   ẑ has a u-dependent mean or variance (ANOVA at 1%): ``ux_reject_rate``.
``elbo``           held-out negative ELBO of the neural encoders (``heldout_neg_elbo``; from training).

The sweep can also record ``edge_growth`` (edges found by pc_always + Fisher-z on row subsamples of
25 / 50 / 100 %); see :mod:`cei_ivae.proxy.sweep`.

Add a diagnostic by writing ``fn(X, U, u, provider) -> dict`` and registering it in ``DIAGNOSTICS``.
"""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np
from scipy.stats import f as f_dist
from scipy.stats import norm


def _oof_residual(y: np.ndarray, A: np.ndarray, seed: int = 0) -> np.ndarray:
    n = len(y)
    if A.shape[1] == 0:
        return y - y.mean()
    folds = np.random.default_rng(seed).permutation(n) % 2
    r = np.zeros(n)
    for f in (0, 1):
        tr, te = folds != f, folds == f
        Ac = np.column_stack([A[tr], np.ones(tr.sum())])
        beta = np.linalg.lstsq(Ac, y[tr], rcond=None)[0]
        r[te] = y[te] - np.column_stack([A[te], np.ones(te.sum())]) @ beta
    return r


def _spec(R: np.ndarray) -> Dict[str, float]:
    n, d = R.shape
    ev = np.sort(np.linalg.eigvalsh(np.corrcoef(R, rowvar=False)))[::-1]
    edge = (1 + np.sqrt(d / n)) ** 2
    return dict(top1=float(ev[0]), n_spikes=int((ev > edge).sum()), excess=float(np.clip(ev - edge, 0, None).sum()))


def spectrum(X, U, u, provider) -> Dict[str, float]:
    naive = {f"spec_{k}_naive": v for k, v in _spec(X).items()}
    if provider is None or provider.k == 0:
        return {**naive, **{f"spec_{k}": v for k, v in _spec(X).items()}}
    R = np.column_stack([_oof_residual(X[:, j], provider.get(provider.node_key(j))) for j in range(X.shape[1])])
    return {**naive, **{f"spec_{k}": v for k, v in _spec(R).items()}}


def copy_latent(X, U, u, provider) -> Dict[str, float]:
    if provider is None or provider.k == 0:
        return {}
    vals = []
    for key in provider.metric_keys():
        Z = provider.get(key)
        k = Z.shape[1]
        c = np.corrcoef(Z, X, rowvar=False)[:k, k:] ** 2
        c[:, list(key)] = 0.0                     # the block never saw these variables
        vals.append(c.max(1))
    v = np.concatenate(vals)
    return dict(copy_r2_max=float(v.max()), copy_r2_mean=float(v.mean()))


def factorization(X, U, u, provider, alpha: float = 0.01) -> Dict[str, float]:
    if provider is None or provider.k < 2:
        return {}
    Z = provider.get(provider.metric_keys()[0])
    levels = np.unique(u)
    abs_c, w = [], []
    Zr = Z.copy()
    for lv in levels:
        m = u == lv
        Zr[m] -= Z[m].mean(0)
        if m.sum() > 20:
            C = np.corrcoef(Z[m], rowvar=False)
            abs_c.append(np.abs(C[np.triu_indices(Z.shape[1], 1)]).mean())
            w.append(m.sum())
    C = np.corrcoef(Zr, rowvar=False)
    r = np.clip(C[np.triu_indices(Z.shape[1], 1)], -0.999999, 0.999999)
    dof = max(len(Z) - len(levels) - 3, 1)
    p = 2 * (1 - norm.cdf(np.abs(np.sqrt(dof) * np.arctanh(r))))
    return dict(fact_abs_corr=float(np.average(abs_c, weights=w)) if w else np.nan,
                fact_reject_rate=float((p < alpha).mean()))


def _anova_p(y: np.ndarray, u: np.ndarray) -> float:
    levels = np.unique(u)
    L, n = len(levels), len(y)
    if L < 2:
        return 1.0
    grand = y.mean()
    ssb = sum((u == lv).sum() * (y[u == lv].mean() - grand) ** 2 for lv in levels)
    ssw = sum(((y[u == lv] - y[u == lv].mean()) ** 2).sum() for lv in levels)
    F = (ssb / (L - 1)) / max(ssw / (n - L), 1e-300)
    return float(1 - f_dist.cdf(F, L - 1, n - L))


def ux(X, U, u, provider, alpha: float = 0.01) -> Dict[str, float]:
    d = X.shape[1]
    rej = 0
    for j in range(d):
        Z = np.zeros((len(X), 0)) if provider is None else provider.get(provider.node_key(j))
        r = _oof_residual(X[:, j], Z)
        pm, pv = _anova_p(r, u), _anova_p(r ** 2, u)
        rej += int(min(pm, pv) < alpha / 2)
    return dict(ux_reject_rate=rej / d)


def elbo(X, U, u, provider) -> Dict[str, float]:
    if provider is None:
        return {}
    v = provider.info.get("heldout_neg_elbo")
    return {} if v is None else dict(heldout_neg_elbo=v)


DIAGNOSTICS: Dict[str, Callable] = {"spectrum": spectrum, "copy": copy_latent, "factorization": factorization,
                                    "ux": ux, "elbo": elbo}
