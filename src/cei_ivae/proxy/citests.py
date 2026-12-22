"""
Conditional-independence tests that **always condition on a latent block**.

``CITester.test_pair(i, j, S)`` returns the p-value of

    X_i ⫫ X_j | X_S, ẑ_(i,j) [, u]

where ``ẑ_(i,j) = provider.get(provider.pair_key(i, j))`` is the block chosen by the proxy (the same
block for every pair, except for leave-pair-out encoders). ``test_latent(l, j, S)`` tests the
footprint edge ẑ_l -- X_j given X_S and the other latents of the block that excludes X_j.

Methods (``method``)
    ``fisherz``  partial correlation, Fisher z-transform. Exact for linear-Gaussian data; invariant
                 only to *affine* re-mixing of ẑ. Uses one covariance matrix per block (fast).
    ``gcm``      Generalised Covariance Measure (Shah & Peters 2020): regress X_i and X_j on the
                 conditioning set, test whether the product of residuals has mean zero.
                 ``regressor="rff"`` (random Fourier features + ridge, non-linear) or ``"linear"``.
    ``kci``      kernel CI test (Zhang et al. 2011) from causal-learn. Slow: keep ``max_samples``
                 around 500-1000.

Add a method by writing a function ``(x, y, W) -> p-value`` and registering it in ``_NONPAR``.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from scipy.stats import norm

METHODS = ("fisherz", "gcm", "kci")
CORRECTIONS = ("none", "naive", "posterior", "half")


# ----------------------------------------------------------------------------
# non-parametric tests on raw arrays
# ----------------------------------------------------------------------------
def _rff_features(W: np.ndarray, n_features: int, rng: np.random.Generator) -> np.ndarray:
    Ws = (W - W.mean(0)) / (W.std(0) + 1e-12)
    gamma = 1.0 / max(W.shape[1], 1)
    Om = rng.normal(0, np.sqrt(2 * gamma), (W.shape[1], n_features))
    b = rng.uniform(0, 2 * np.pi, n_features)
    return np.column_stack([Ws, np.sqrt(2.0 / n_features) * np.cos(Ws @ Om + b)])


def residualize(y: np.ndarray, W: np.ndarray, regressor: str = "rff", n_features: int = 200,
                ridge: float = 1e-3, seed: int = 0, ctx: Optional[np.ndarray] = None) -> np.ndarray:
    """Residual of ``y`` after regressing it on ``W`` (``linear`` OLS or ``rff`` ridge).

    ``ctx`` (e.g. one-hot u) enters as *linear* columns next to the random features, never inside them:
    putting one-hot columns into the RFF map dilutes its bandwidth (gamma = 1 / dim) and was found to add
    spurious edges to the oracle in MLP worlds (RQ2 audit, common ground)."""
    y = y - y.mean()
    C = np.zeros((len(y), 0)) if ctx is None else np.asarray(ctx, float)
    if W.shape[1] == 0 and C.shape[1] == 0:
        return y
    if regressor == "linear":
        F = np.column_stack([W, C, np.ones(len(W))])
        return y - F @ np.linalg.lstsq(F, y, rcond=None)[0]
    F = _rff_features(W, n_features, np.random.default_rng(seed)) if W.shape[1] else np.zeros((len(y), 0))
    F = np.column_stack([F, C])
    F = F - F.mean(0)
    G = F.T @ F + ridge * len(F) * np.eye(F.shape[1])
    return y - F @ np.linalg.solve(G, F.T @ y)


def gcm_pvalue(x: np.ndarray, y: np.ndarray, W: np.ndarray, regressor: str = "rff", seed: int = 0,
               ctx: Optional[np.ndarray] = None, **_) -> float:
    rx = residualize(x, W, regressor, seed=seed, ctx=ctx)
    ry = residualize(y, W, regressor, seed=seed + 1, ctx=ctx)
    R = rx * ry
    sd = R.std()
    if sd < 1e-12:
        return 1.0
    T = np.sqrt(len(R)) * R.mean() / sd
    return float(2 * (1 - norm.cdf(abs(T))))


def _gauss_gram(A: np.ndarray, theta: Optional[float]) -> np.ndarray:
    """Centred Gaussian Gram matrix exp(-theta/2 ||a-b||^2); ``theta=None``: causal-learn's median rule
    (sigma = sqrt(2) x median pairwise distance)."""
    from scipy.spatial.distance import pdist, squareform
    sq = pdist(A, "sqeuclidean")
    if theta is None:
        pos = sq[sq > 0]
        theta = 0.5 / float(np.median(np.sqrt(pos))) ** 2 if len(pos) else 1.0
    K = squareform(np.exp(-0.5 * theta * sq))
    np.fill_diagonal(K, 1.0)
    m = K.mean(0)
    return K - m[:, None] - m[None, :] + m.mean()


class _MatrixCache:
    """Least-recently-used cache of matrices, bounded in bytes (per process). A PC run asks for the same
    conditioning set, and the same (variable, conditioning set), many times."""

    def __init__(self, max_bytes: float = 4e8):
        self.max_bytes, self.bytes, self.d = max_bytes, 0, OrderedDict()

    def get(self, key, make):
        if key in self.d:
            self.d.move_to_end(key)
            return self.d[key]
        M = make()
        self.d[key] = M
        self.bytes += M.nbytes
        while self.bytes > self.max_bytes and len(self.d) > 1:
            self.bytes -= self.d.popitem(last=False)[1].nbytes
        return M


_KCI_CACHE = _MatrixCache()


def _digest(*arrays) -> bytes:
    h = hashlib.sha1()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
        h.update(str(a.shape).encode())
    return h.digest()


def _zscore(A: np.ndarray) -> np.ndarray:
    s = A.std(0, ddof=1)
    return (A - A.mean(0)) / np.where(s > 0, s, 1.0)


def kci_pvalue(x: np.ndarray, y: np.ndarray, W: np.ndarray, kci_width: str = "empirical",
               ctx: Optional[np.ndarray] = None, **_) -> float:
    """KCI (Zhang et al. 2011) with Gaussian kernels and the gamma approximation. ``kci_width``:
    ``"empirical"`` (the package default, used by the RQ sweeps) or ``"median"`` (RQ3's KCI runs,
    ``RQ3_Ruche_2026-12-11/skeleton.py``; the common-ground KCI slice uses it). ``ctx`` is appended to the
    conditioning set.

    Same statistic and null as causal-learn's ``KCI_CInd(approx=True)``, without its eigendecompositions.
    The gamma parameters only need tr(M) and tr(M^2), where M is the Gram matrix of the products of the
    eigenvectors of KxR and KyR; that matrix is the elementwise product KxR * KyR. causal-learn also drops
    eigenvalues below 1e-5 of the largest, which moves p-values by far less than any alpha used here
    (``test_fast_kci_matches_causal_learn``)."""
    from scipy.linalg import cho_factor, cho_solve
    from scipy.stats import gamma
    if ctx is not None and ctx.shape[1]:
        W = np.column_stack([W, ctx])
    n = len(x)
    if W.shape[1] == 0 or (kci_width == "median" and n > 1000) or kci_width not in ("median", "empirical"):
        # the unconditional test is already cheap; above 1000 rows the median rule draws a random subsample
        from causallearn.utils.KCI.KCI import KCI_CInd, KCI_UInd
        if W.shape[1] == 0:
            p, _ = KCI_UInd(approx=True, est_width=kci_width).compute_pvalue(x[:, None], y[:, None])
        else:
            p, _ = KCI_CInd(approx=True, est_width=kci_width).compute_pvalue(x[:, None], y[:, None], W)
        return float(p)
    Z = _zscore(W)
    theta = None
    if kci_width == "empirical":
        width = 1.2 if n < 200 else 0.7 if n < 1200 else 0.4
        theta = 1.0 / width ** 2 / Z.shape[1]
    eps, wkey = 1e-3, _digest(W) + kci_width.encode()

    def ridge():
        c = cho_factor(_gauss_gram(Z, theta) + eps * np.eye(n), lower=True, overwrite_a=True, check_finite=False)
        return eps * cho_solve(c, np.eye(n), overwrite_b=True, check_finite=False)

    def residual_gram(A):
        R = _KCI_CACHE.get(wkey, ridge)
        return R @ _gauss_gram(A, theta) @ R
    KxR = _KCI_CACHE.get((wkey, "x", _digest(x)),
                         lambda: residual_gram(np.column_stack([_zscore(x[:, None]), 0.5 * Z])))
    KyR = _KCI_CACHE.get((wkey, "y", _digest(y)), lambda: residual_gram(_zscore(y[:, None])))
    M = KxR * KyR
    mean, var = float(np.trace(M)), 2 * float(np.sum(M ** 2))
    return float(1 - gamma.cdf(M.sum(), mean ** 2 / var, 0, var / mean))


_NONPAR: Dict[str, Callable] = {"gcm": gcm_pvalue, "kci": kci_pvalue}


# ----------------------------------------------------------------------------
# tester
# ----------------------------------------------------------------------------
class CITester:
    """CI tests over the observed variables X, always conditioning on the proxy block.

    Parameters
    ----------
    X : (n, d) observed data
    provider : :class:`~cei_ivae.proxy.encoders.ProxyProvider` (or None for no proxy)
    method : ``fisherz`` | ``gcm`` | ``kci``
    extra : (n, e) optional block always conditioned on as well (e.g. one-hot u)
    max_samples : sub-sample the rows (recommended for ``kci``)
    regressor : for ``gcm``: ``rff`` or ``linear``
    rows : explicit row subset (overrides ``max_samples``; used for N-subsampling diagnostics)
    correction : covariance correction of the latent block (``fisherz`` only, RQ1):
        ``none``      the block as it is;
        ``naive``     add the posterior covariance to the block's covariance, whatever the encoder
                      (the in-sample correction applied as is);
        ``posterior`` the correction that matches how the block was built: subtract the noise covariance
                      for a noisy oracle; for a posterior-mean proxy add the posterior covariance and, for
                      the features the encoder did not see (leave-pair-out key), recalibrate their
                      covariance with the block (regression calibration: Cov(X_j, H) = Cov(X_j, ẑ)
                      Cov(ẑ)^-1 Cov(H)). For in-sample proxies ``naive`` and ``posterior`` coincide;
        ``half``      remove only 50 % of the projection on the block, for any proxy (RQ3's fixed-weight
                      comparator; no posterior information needed).
    """

    def __init__(self, X: np.ndarray, provider=None, method: str = "fisherz", extra: Optional[np.ndarray] = None,
                 max_samples: Optional[int] = None, seed: int = 0, regressor: str = "rff",
                 rows: Optional[np.ndarray] = None, correction: str = "none", kci_width: str = "empirical"):
        if correction not in CORRECTIONS:
            raise ValueError(f"unknown correction '{correction}'")
        if correction != "none" and method != "fisherz":
            raise ValueError("the covariance correction is defined for fisherz only")
        self.correction = correction
        self.kci_width = kci_width
        if method not in METHODS and method not in _NONPAR:
            raise ValueError(f"unknown CI test '{method}'")
        n = len(X)
        if rows is None:
            rows = np.arange(n)
            if max_samples is not None and n > max_samples:
                rows = np.sort(np.random.default_rng(seed).choice(n, max_samples, replace=False))
        self.rows = rows
        self.X = X[rows]
        self.n, self.d = self.X.shape
        self.provider, self.method, self.seed, self.regressor = provider, method, seed, regressor
        self.extra = np.zeros((self.n, 0)) if extra is None else np.asarray(extra, float)[rows]
        self.n_tests = 0
        self._cov: Dict[tuple, np.ndarray] = {}
        if method == "fisherz":
            Xe = np.column_stack([self.X, self.extra])
            self._Xe_c = Xe - Xe.mean(0)
            self._C_xe = self._Xe_c.T @ self._Xe_c / (self.n - 1)

    # -- blocks -----------------------------------------------------------------------------------
    def block(self, key: tuple) -> np.ndarray:
        if self.provider is None:
            return np.zeros((self.n, 0))
        return self.provider.get(key)[self.rows]

    def _pair_key(self, i, j):
        return () if self.provider is None else self.provider.pair_key(i, j)

    def _node_key(self, j):
        return () if self.provider is None else self.provider.node_key(j)

    def _covariance(self, key: tuple) -> np.ndarray:
        """Covariance of [X, extra, Z_key] (columns in that order)."""
        C = self._cov.get(key)
        if C is None:
            post = None
            if self.correction not in ("none", "half") and self.provider is not None:
                post = self.provider.posterior(key)
                if post is None:
                    raise ValueError("this proxy gives no posterior information for the correction")
            Z = self.block(key) if post is None else post[0][self.rows]
            Zc = Z - Z.mean(0)
            cross = self._Xe_c.T @ Zc / (self.n - 1)
            Czz = Zc.T @ Zc / (self.n - 1)
            if self.correction == "half":              # C_xx - C_xz (2 C_zz)^-1 C_zx removes half the projection
                Czz = 2 * Czz
            if post is not None:
                Sigma, error = post[1], post[2]
                if error == "classical" and self.correction == "posterior":
                    Czz_new = Czz - Sigma
                else:
                    Czz_new = Czz + Sigma
                if self.correction == "posterior" and error == "posterior" and len(key):
                    unseen = np.asarray(key, dtype=int)
                    cross[unseen] = cross[unseen] @ np.linalg.solve(Czz, Czz_new)
                Czz = Czz_new
            C = np.block([[self._C_xe, cross], [cross.T, Czz]])
            if post is not None:                   # back onto the positive semi-definite cone
                w, V = np.linalg.eigh((C + C.T) / 2)
                C = (V * np.maximum(w, 1e-8)) @ V.T
            self._cov[key] = C
        return C

    @staticmethod
    def _rho(C: np.ndarray, a: int, b: int, cond: Sequence[int]) -> float:
        idx = [a, b, *cond]
        P = np.linalg.pinv(C[np.ix_(idx, idx)])
        r = -P[0, 1] / np.sqrt(max(P[0, 0] * P[1, 1], 1e-300))
        return float(np.clip(r, -0.9999999, 0.9999999))

    def _fisher(self, C: np.ndarray, a: int, b: int, cond: Sequence[int]) -> float:
        r = self._rho(C, a, b, cond)
        dof = max(self.n - len(cond) - 3, 1)
        return float(2 * (1 - norm.cdf(abs(np.sqrt(dof) * np.arctanh(r)))))

    # -- public tests -----------------------------------------------------------------------------
    def test_pair(self, i: int, j: int, S: Sequence[int] = ()) -> float:
        """p-value of X_i ⫫ X_j | X_S, extra, ẑ_(i,j)."""
        self.n_tests += 1
        key = self._pair_key(i, j)
        if self.method == "fisherz":
            C = self._covariance(key)
            e = self.extra.shape[1]
            cond = list(S) + list(range(self.d, self.d + e)) + list(range(self.d + e, C.shape[0]))
            return self._fisher(C, i, j, cond)
        W = np.column_stack([self.X[:, list(S)], self.block(key)])
        return _NONPAR[self.method](self.X[:, i], self.X[:, j], W, regressor=self.regressor, seed=self.seed,
                                    kci_width=self.kci_width, ctx=self.extra)

    def partial_corr(self, i: int, j: int, S: Sequence[int] = ()) -> float:
        """The (corrected) partial correlation behind ``test_pair`` (``fisherz`` only)."""
        if self.method != "fisherz":
            raise ValueError("partial_corr is defined for fisherz only")
        C = self._covariance(self._pair_key(i, j))
        return self._rho(C, i, j, list(S) + list(range(self.d, C.shape[0])))

    def test_latent(self, l: int, j: int, S: Sequence[int] = ()) -> float:
        """p-value of ẑ_l ⫫ X_j | X_S, extra, other latents (block that excludes X_j)."""
        self.n_tests += 1
        key = self._node_key(j)
        if self.method == "fisherz":
            C = self._covariance(key)
            e = self.extra.shape[1]
            k = C.shape[0] - self.d - e
            zc = [self.d + e + m for m in range(k) if m != l]
            cond = list(S) + list(range(self.d, self.d + e)) + zc
            return self._fisher(C, self.d + e + l, j, cond)
        Z = self.block(key)
        W = np.column_stack([self.X[:, list(S)], np.delete(Z, l, axis=1)])
        return _NONPAR[self.method](Z[:, l], self.X[:, j], W, regressor=self.regressor, seed=self.seed,
                                    kci_width=self.kci_width, ctx=self.extra)

    @property
    def k(self) -> int:
        return 0 if self.provider is None else self.provider.k
