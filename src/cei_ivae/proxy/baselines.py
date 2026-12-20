"""
External and no-proxy baselines of the common ground (``docs/COMMON_GROUND.md``, Table 1 families B and C).

Every baseline returns a :class:`~cei_ivae.proxy.learners.LearnerResult` over X with its ``output`` type,
so :mod:`cei_ivae.proxy.scoring` applies the right rule. **u is part of the observed set** (Section 3.7):

* constraint-based learners (FCI, JCI-FCI) condition on u in every test through
  :class:`~cei_ivae.proxy.learners.ContextCIT`;
* score-based learners (GES, LRpS + GES, R^2-sort-and-regress) work on X with the one-hot u partialled
  out linearly (:func:`partial_out`). For Gaussian scores this is conditioning on u's mean effects; with
  variance modulation u has none on X, so these learners are unaffected, which is why the generator's
  "u-context" problem (Section 3.7) concerns the nonlinear CI tests only.

=================  ==========================================================================  ========
learner name       what                                                                        output
=================  ==========================================================================  ========
``fci``            FCI on X, u always conditioned on                                           pag
``jci_fci``        FCI on [u, X] with u a single categorical context node in tier 0 (JCI)      pag
``ges``            GES (BIC) on X                                                              cpdag
``lrps_ges``       LRpS (sparse minus low-rank precision, Frot et al. 2019) then GES           cpdag
``lrps_pc``        LRpS then PC (Fisher-z on the deconfounded covariance)                      cpdag
``camuv``          CAM-UV (Maeda & Shimizu 2021), needs ``pygam``                              camuv
``r2sort``         R^2-sort-and-regress (Reisach et al.): the sortability control               cpdag
``decamfounder``   not implemented yet (no maintained Python package)                          --
=================  ==========================================================================  ========

LRpS is ported from ``scripts/rq1/lrps.py`` (Xavier, RQ1); the ADMM and the pseudo-data trick for GES
are unchanged. Its default hyper-parameters are the ones Xavier tuned on development worlds
(``scripts/rq1/hyperparametres.json``: alpha 0.02, beta 0.05, linear, d=30); re-tune them on held-out
development seeds of the common ground before the full sweep, never on the scored worlds.
"""

from __future__ import annotations

import contextlib
import io
import time
from typing import Optional

import numpy as np

from .learners import LearnerResult, nodes_learner

BASELINES = ("fci", "jci_fci", "ges", "lrps_ges", "lrps_pc", "camuv", "r2sort", "decamfounder")
LRPS_DEFAULTS = dict(alpha=0.02, beta=0.05)


def partial_out(X: np.ndarray, ctx: Optional[np.ndarray]) -> np.ndarray:
    """Residuals of X after an OLS regression on [1, ctx] (ctx: one-hot u without its first column)."""
    if ctx is None or ctx.shape[1] == 0:
        return X - X.mean(0)
    F = np.column_stack([np.ones(len(X)), ctx])
    return X - F @ np.linalg.lstsq(F, X, rcond=None)[0]


# ----------------------------------------------------------------------------
# LRpS (Chandrasekaran, Parrilo & Willsky 2012; ADMM of Ma, Xue & Zou 2013) -- from scripts/rq1/lrps.py
# ----------------------------------------------------------------------------
def _soft(A, t):
    return np.sign(A) * np.maximum(np.abs(A) - t, 0.0)


def lrps(C: np.ndarray, alpha: float, beta: float, mu: float = 0.1, iterations: int = 1000, tol: float = 1e-6):
    """``(S, L)``: S sparse, L positive semi-definite, observed precision ~ S - L, from a correlation C.
    min <R, C> - logdet R + alpha ||S||_1 (off-diagonal) + beta tr(L)  s.t.  R = S - L."""
    d = len(C)
    S, L, Lam = np.eye(d), np.zeros((d, d)), np.zeros((d, d))
    off = ~np.eye(d, dtype=bool)
    for _ in range(iterations):
        K = (S - L) - mu * (C - Lam)
        K = (K + K.T) / 2
        val, vec = np.linalg.eigh(K)
        R = vec @ np.diag((val + np.sqrt(val ** 2 + 4 * mu)) / 2) @ vec.T
        A = R + L - mu * Lam
        S_new = np.where(off, _soft(A, alpha * mu), A)
        B = S_new - R + mu * Lam - mu * beta * np.eye(d)
        B = (B + B.T) / 2
        val, vec = np.linalg.eigh(B)
        L_new = vec @ np.diag(np.maximum(val, 0.0)) @ vec.T
        Lam = Lam - (R - S_new + L_new) / mu
        gap = np.linalg.norm(S_new - S) + np.linalg.norm(L_new - L)
        S, L = S_new, L_new
        if gap < tol * d:
            break
    return S, L


def covariance_lrps(X: np.ndarray, alpha: float, beta: float):
    """Covariance of X with the low-rank (hidden) part removed, on the data scale; and the rank of L."""
    Xc = X - X.mean(0)
    s = Xc.std(0)
    S, L = lrps(np.corrcoef(Xc.T), alpha, beta)
    val, vec = np.linalg.eigh((S + S.T) / 2)
    S_inv = vec @ np.diag(1 / np.clip(val, 1e-6, None)) @ vec.T
    rank = int((np.linalg.eigvalsh(L) > 1e-4 * max(np.trace(L), 1e-12)).sum())
    return S_inv * np.outer(s, s), rank


def pseudo_data(X: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
    """Data of the same size whose empirical covariance is exactly Sigma (for covariance-only scores)."""
    Xc = X - X.mean(0)
    val, vec = np.linalg.eigh(np.cov(Xc.T))
    white = Xc @ vec @ np.diag(1 / np.sqrt(np.clip(val, 1e-12, None))) @ vec.T
    val, vec = np.linalg.eigh(Sigma)
    return white @ vec @ np.diag(np.sqrt(np.clip(val, 0, None))) @ vec.T


# ----------------------------------------------------------------------------
# other baselines
# ----------------------------------------------------------------------------
def r2_sort_regress(X: np.ndarray) -> np.ndarray:
    """R^2-SortnRegress: order the variables by R^2(X_j | X_-j), regress each on its predecessors with
    LassoLarsIC (BIC); non-zero coefficients are parents. Returns a DAG (package convention)."""
    from sklearn.linear_model import LassoLarsIC
    X = (X - X.mean(0)) / (X.std(0) + 1e-12)
    d = X.shape[1]
    r2 = np.empty(d)
    for j in range(d):
        A = np.column_stack([np.delete(X, j, 1), np.ones(len(X))])
        r = X[:, j] - A @ np.linalg.lstsq(A, X[:, j], rcond=None)[0]
        r2[j] = 1 - r.var()
    order = np.argsort(r2)
    D = np.zeros((d, d), int)
    for pos in range(1, d):
        j, prev = order[pos], order[:pos]
        coef = LassoLarsIC(criterion="bic").fit(X[:, prev], X[:, j]).coef_
        D[prev[np.abs(coef) > 1e-8], j] = 1
    return D


def camuv(X: np.ndarray, alpha: float = 0.01, max_explanatory: int = 3) -> LearnerResult:
    try:
        from causallearn.search.FCMBased.lingam.CAMUV import execute
    except ImportError as e:  # pygam missing
        raise ImportError("CAM-UV needs pygam (pip install pygam)") from e
    P, U = execute(X, alpha, max_explanatory)
    d = X.shape[1]
    A = np.zeros((d, d), int)
    for j, parents in enumerate(P):
        for i in parents:
            A[int(i), j] = 1
    pairs = [tuple(sorted(int(v) for v in pr)) for pr in U]
    return LearnerResult(adj=A, output="camuv", info=dict(confounded_pairs=pairs))


def run_baseline(name: str, X: np.ndarray, ctx: Optional[np.ndarray] = None, u: Optional[np.ndarray] = None,
                 ci_test: str = "fisherz", alpha: float = 0.01, max_k: Optional[int] = 3, regressor: str = "rff",
                 seed: int = 0, lrps_alpha: float = LRPS_DEFAULTS["alpha"],
                 lrps_beta: float = LRPS_DEFAULTS["beta"]) -> LearnerResult:
    """Run baseline ``name`` on X. ``ctx`` is the one-hot u (first level dropped), ``u`` its integer labels
    (needed by ``jci_fci``)."""
    t0 = time.time()
    Z0 = np.zeros((len(X), 0))
    if name == "fci":
        res = nodes_learner("fci_nodes", X, Z0, ci_test=ci_test, alpha=alpha, max_k=max_k, context=ctx,
                            regressor=regressor, seed=seed)
    elif name == "jci_fci":
        if u is None:
            raise ValueError("jci_fci needs the integer labels of u")
        res = nodes_learner("fci_nodes", X, Z0, ci_test=ci_test, alpha=alpha, max_k=max_k, regressor=regressor,
                            seed=seed, context_node=u)
    elif name in ("ges", "lrps_ges", "lrps_pc", "r2sort"):
        Xr = partial_out(X, ctx)
        info = {}
        if name.startswith("lrps"):
            Sig, rank = covariance_lrps(Xr, lrps_alpha, lrps_beta)
            Xr = pseudo_data(Xr, Sig)
            info.update(lrps_rank=rank, lrps_alpha=lrps_alpha, lrps_beta=lrps_beta)
        if name == "r2sort":
            res = LearnerResult(adj=r2_sort_regress(Xr), output="cpdag")
        elif name == "lrps_pc":
            from .citests import CITester
            from .learners import pc_always
            res = pc_always(CITester(Xr, None), alpha=alpha, max_k=max_k, footprints=False)
        else:
            res = nodes_learner("ges_nodes", Xr, Z0)
        res.info.update(info)
    elif name == "camuv":
        res = camuv(partial_out(X, ctx), alpha=alpha)
    elif name == "decamfounder":
        raise NotImplementedError("DeCAMFounder (Agrawal et al. 2023) is not implemented: no maintained "
                                  "Python package; port the authors' code before the MLP columns of Table 1")
    else:
        raise ValueError(f"unknown baseline '{name}'; known: {BASELINES}")
    res.info["seconds"] = round(time.time() - t0, 3)
    res.info["baseline"] = name
    return res
