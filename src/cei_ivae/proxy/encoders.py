"""
Confounder proxies ẑ: what is conditioned on in place of the hidden confounders H.

A proxy is described by a :class:`ProxySpec` and built by :func:`build_proxy` into a
:class:`ProxyProvider`. The provider answers one question for the CI tests:

    *which latent block ẑ should the test of the pair (X_i, X_j) condition on?*

For ordinary encoders the answer is the same block for every pair. For **leave-pair-out**
encoders it is a block computed *without* X_i and X_j, which removes the direct dependence of ẑ
on the tested pair (mechanism 2 of the research plan).

Kinds of proxy (``kind``)
    ``none``          no proxy (naive discovery on X)
    ``oracle``        the true H
    ``noisy_oracle``  H + independent noise with per-component R^2(H_k | ẑ_k) = ``r2``
                      (a proxy that is *not* a function of X: mechanism 1 only)
    ``xproj``         best linear function of X for H (a perfect linear encoder; uses the truth)
    ``pca``           top-k principal components of X
    ``fa``            factor analysis with k factors (heteroscedastic noise), posterior mean
    ``struct``        linear factor model whose noise keeps the X-X structure: Cov(X) = L L' + Omega with
                      Omega non-diagonal (``noise``: ``oracle`` = Omega from the true H, ``lrps`` = sparse
                      minus low-rank precision, ``glasso_em`` = EM with a sparse noise precision);
                      in-sample only, posterior mean and covariance in closed form
    ``vae``           plain VAE (non-identifiable control), posterior mean
    ``ivae``          iVAE with u = the dataset's auxiliary variable, posterior mean

Encoder variants (``encoder``)
    ``insample``      fit on all rows and all features, encode all rows (the current pipeline)
    ``crossfit``      K-fold over *rows*: fit on K-1 folds, encode the held-out fold (each fold is
                      mapped linearly onto the latent coordinates of the first fold's model)
    ``lpo_blocks``    leave-pair-out over *features*: features are split into ``blocks`` groups;
                      the test of (X_i, X_j) uses an encoder trained without the group(s) of
                      X_i and X_j. ``blocks + blocks*(blocks-1)/2`` encoders in total.
    ``lpo_exact``     exact leave-pair-out: one encoder per pair, without X_i and X_j. Cheap for
                      linear kinds (pca, xproj); neural kinds need ``allow_expensive: true``.
    ``lno_true``      leave-neighbourhood-out: the test of (X_i, X_j) uses an encoder trained without
                      X_i, X_j *and their neighbours* in the true X-X skeleton (an instrument: it uses
                      the truth). Removes the leakage that survives lpo_exact through the neighbours,
                      which carry the tested pair's noise (RQ2, sub-question 2.5).
    ``lno_est``       the same with the neighbours in the skeleton of naive PC on X (Fisher-z,
                      alpha = 0.01, max_k = 3): the usable version.
                      If excluding the neighbourhood leaves fewer than k + 2 features, both lno
                      variants fall back to excluding the pair only (``info["lno_fallback"]``).

Transforms (``transform``), applied after encoding, to test invariance claims
    ``none`` | ``rotate`` (random orthogonal mix) | ``nonlinear`` (invertible componentwise map,
    then a random invertible mix).

The latent dimension ``k`` is an int or a string relative to the true number of confounders q:
``"q"``, ``"q-1"``, ``"q+2"``...
"""

from __future__ import annotations

import itertools
import zlib
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

KINDS = ("none", "oracle", "noisy_oracle", "xproj", "pca", "fa", "struct", "vae", "ivae")
ENCODERS = ("insample", "crossfit", "lpo_blocks", "lpo_exact", "lno_true", "lno_est")
PAIR_ENCODERS = ("lpo_blocks", "lpo_exact", "lno_true", "lno_est")     # a different block per pair
_PER_PAIR = ("lpo_exact", "lno_true", "lno_est")                       # one encoder per pair
TRANSFORMS = ("none", "rotate", "nonlinear")
NEURAL = ("vae", "ivae")
_TRUTH_KINDS = ("oracle", "noisy_oracle", "xproj")

Key = Tuple[int, ...]  # sorted indices of the observed variables the encoder must NOT see


@dataclass
class ProxySpec:
    """One proxy configuration. Every field can be given as a list in a sweep config."""

    kind: str = "ivae"
    k: Union[int, str] = "q"
    encoder: str = "insample"
    transform: str = "none"
    r2: float = 0.95                 # noisy_oracle only
    folds: int = 5                   # crossfit only
    blocks: int = 5                  # lpo_blocks only
    preset: str = "fast"             # vae / ivae: training preset (cei_ivae.failure_modes.grid.BUILTIN_PRESETS)
    model: dict = field(default_factory=dict)      # vae / ivae: IVAEConfig overrides
    training: dict = field(default_factory=dict)   # vae / ivae: TrainConfig overrides
    allow_expensive: bool = False
    noise: str = "lrps"              # struct only: oracle | lrps | glasso_em
    alpha: float = 0.02              # struct: l1 weight (lrps, glasso_em)
    beta: float = 0.05               # struct: trace weight (lrps)

    def validate(self) -> None:
        assert self.kind in KINDS, f"kind must be one of {KINDS}"
        assert self.encoder in ENCODERS, f"encoder must be one of {ENCODERS}"
        assert self.transform in TRANSFORMS, f"transform must be one of {TRANSFORMS}"
        if self.kind == "struct":
            assert self.encoder == "insample", "struct is in-sample only"
            assert self.noise in ("oracle", "lrps", "glasso_em"), "noise must be oracle, lrps or glasso_em"
        if self.encoder in _PER_PAIR and self.kind in NEURAL and not self.allow_expensive:
            raise ValueError(f"{self.encoder} with a neural encoder trains one model per pair; "
                             "use lpo_blocks, or set allow_expensive: true")

    @property
    def uses_encoder(self) -> bool:
        """False for proxies whose encoder variant is meaningless (none, oracle, noisy_oracle)."""
        return self.kind not in ("none", "oracle", "noisy_oracle")

    @property
    def stochastic(self) -> bool:
        """True if the model seed changes the proxy."""
        return self.kind in NEURAL or self.kind == "noisy_oracle" or self.transform != "none" \
            or self.encoder in ("crossfit", "lpo_blocks")

    def label(self) -> str:
        parts = [self.kind]
        if self.kind == "noisy_oracle":
            parts.append(f"r2={self.r2}")
        if self.kind == "struct":
            parts.append(self.noise + ("" if self.noise == "oracle" else f"(a={self.alpha}"
                                       + (f",b={self.beta})" if self.noise == "lrps" else ")")))
        if self.kind != "none":
            parts.append(f"k={self.k}")
        if self.uses_encoder:
            parts.append(self.encoder)
        if self.transform != "none":
            parts.append(self.transform)
        return "|".join(parts)

    def to_dict(self) -> dict:
        return asdict(self)


def resolve_k(k: Union[int, str], q: int, d: int) -> int:
    """``3`` -> 3; ``"q"`` -> q; ``"q+2"`` -> q + 2. Clipped to [1, d - 3]."""
    if isinstance(k, str):
        s = k.replace(" ", "")
        if not s.startswith("q"):
            k = int(s)
        else:
            k = q + (int(s[1:]) if len(s) > 1 else 0)
    return int(min(max(int(k), 1), max(d - 3, 1)))


# ----------------------------------------------------------------------------
# small linear helpers
# ----------------------------------------------------------------------------
def _ols_fit(A: np.ndarray, Y: np.ndarray) -> np.ndarray:
    Ac = np.column_stack([A, np.ones(len(A))])
    return np.linalg.lstsq(Ac, Y, rcond=None)[0]


def _ols_predict(A: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return np.column_stack([A, np.ones(len(A))]) @ beta


def _pca_fit(A: np.ndarray, k: int):
    mu, sd = A.mean(0), A.std(0) + 1e-12
    C = np.cov((A - mu) / sd, rowvar=False)
    w, V = np.linalg.eigh(C)
    return mu, sd, V[:, ::-1][:, :k]


def _pca_apply(A: np.ndarray, fit) -> np.ndarray:
    mu, sd, V = fit
    return ((A - mu) / sd) @ V


def _struct_posterior(C: np.ndarray, Omega: np.ndarray, k: int):
    """Linear map and posterior covariance of a k-factor model Cov(X) = C = L L' + Omega.

    L L' is the rank-k PSD part of C - Omega (top eigenpairs), so in latent coordinates with
    Var(H) = I and Cov(X, H) = L: E[H | x] = L' C^-1 x and Cov(H | x) = I - L' C^-1 L. With this
    posterior, the in-sample correction rebuilds Cov(X, H) = L and Var(H) = I exactly, so
    Cov(X | H) = C - L L' : the CI tests given H use the X-X structure kept in Omega."""
    w, V = np.linalg.eigh((C - Omega + (C - Omega).T) / 2)
    w, V = w[::-1][:k], V[:, ::-1][:, :k]
    L = V * np.sqrt(np.maximum(w, 1e-9))
    CiL = np.linalg.solve(C, L)
    Sigma = np.eye(k) - L.T @ CiL
    w, V = np.linalg.eigh((Sigma + Sigma.T) / 2)
    return CiL, (V * np.maximum(w, 1e-8)) @ V.T


def _lrps_noise_cov(X: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """Covariance of X once the low-rank part of the precision is removed (S^-1 of S - L), data scale.
    Sparse minus low-rank precision (Chandrasekaran, Parrilo, Willsky 2012), ADMM of Ma, Xue, Zou 2013,
    on the correlation matrix."""
    Xc = X - X.mean(0)
    sd = Xc.std(0, ddof=1)
    C = np.corrcoef(Xc, rowvar=False)
    d = len(C)
    S, Lr, Lam, mu = np.eye(d), np.zeros((d, d)), np.zeros((d, d)), 0.1
    off = ~np.eye(d, dtype=bool)
    for _ in range(1000):
        K = (S - Lr) - mu * (C - Lam)
        w, V = np.linalg.eigh((K + K.T) / 2)
        R = (V * ((w + np.sqrt(w ** 2 + 4 * mu)) / 2)) @ V.T
        A = R + Lr - mu * Lam
        S_new = np.where(off, np.sign(A) * np.maximum(np.abs(A) - alpha * mu, 0.0), A)
        B = S_new - R + mu * Lam - mu * beta * np.eye(d)
        w, V = np.linalg.eigh((B + B.T) / 2)
        L_new = (V * np.maximum(w, 0.0)) @ V.T
        Lam = Lam - (R - S_new + L_new) / mu
        gap = np.linalg.norm(S_new - S) + np.linalg.norm(L_new - Lr)
        S, Lr = S_new, L_new
        if gap < 1e-6 * d:
            break
    w, V = np.linalg.eigh((S + S.T) / 2)
    return ((V / np.clip(w, 1e-6, None)) @ V.T) * np.outer(sd, sd)


def _glasso_precision(R: np.ndarray, alpha: float) -> np.ndarray:
    from sklearn.covariance import graphical_lasso
    s = np.sqrt(np.clip(np.diag(R), 1e-6, None))
    C = R / np.outer(s, s)
    C = (C + C.T) / 2 + 1e-6 * np.eye(len(C))
    for ridge in (0.0, 1e-3, 1e-2, 5e-2):
        try:
            _, T = graphical_lasso(C + ridge * np.eye(len(C)), alpha=alpha, max_iter=200, tol=1e-4)
            return T / np.outer(s, s)
        except FloatingPointError:
            continue
    return np.diag(1 / np.diag(R))


def _glasso_em(X: np.ndarray, U: np.ndarray, k: int, alpha: float, seed: int, iterations: int = 40):
    """Noise precision of x = W z + e, e ~ N(0, Theta^-1), z | u ~ N(0, diag(lam_u)), by EM with a
    graphical-lasso M-step for Theta (linear iVAE with structured noise). Returns Theta."""
    from sklearn.decomposition import FactorAnalysis
    Xc = X - X.mean(0)
    n = len(Xc)
    env = U.argmax(1) if (U is not None and U.ndim == 2 and U.shape[1] > 0) else np.zeros(n, int)
    E = env.max() + 1
    fa = FactorAnalysis(n_components=k, random_state=seed).fit(Xc)
    W, Theta, lam = fa.components_.T.copy(), np.diag(1 / fa.noise_variance_), np.ones((E, k))
    S = Xc.T @ Xc / n
    M = np.zeros((n, k))
    for _ in range(iterations):
        WtT = W.T @ Theta
        Ezz = np.zeros((k, k))
        Ediag = np.zeros((n, k))
        for e in range(E):
            ix = env == e
            P = np.linalg.inv(np.diag(1 / lam[e]) + WtT @ W)
            m = Xc[ix] @ (P @ WtT).T
            M[ix] = m
            Ezz += ix.sum() * P + m.T @ m
            Ediag[ix] = np.diag(P)[None, :] + m ** 2
        W = (Xc.T @ M) @ np.linalg.inv(Ezz)
        R = S - W @ (M.T @ Xc / n)
        Theta = _glasso_precision((R + R.T) / 2, alpha)
        for e in range(E):
            lam[e] = np.clip(Ediag[env == e].mean(0), 1e-4, None)
        sc = np.sqrt(lam.mean(0))
        W, lam = W * sc, lam / sc ** 2
    return Theta


def _fa_fit(A: np.ndarray, k: int, seed: int):
    from sklearn.decomposition import FactorAnalysis
    return FactorAnalysis(n_components=k, random_state=seed).fit(A)


def _folds(n: int, K: int, seed: int) -> np.ndarray:
    return np.random.default_rng([seed, 31]).permutation(n) % K


def _random_orthogonal(k: int, rng: np.random.Generator) -> np.ndarray:
    Q, R = np.linalg.qr(rng.standard_normal((k, k)))
    return Q * np.sign(np.diag(R))


# ----------------------------------------------------------------------------
# provider
# ----------------------------------------------------------------------------
class ProxyProvider:
    """Latent blocks ẑ for the CI tests.

    ``get(key)`` returns the (n, k) block computed without the observed variables in ``key``.
    ``pair_key(i, j)`` / ``node_key(j)`` give the key to use for the test of a pair / of the
    footprint edge latent -> X_j. For non-leave-pair-out encoders every key is ``()``.
    ``adjacency`` (d x d, true X-X skeleton) is needed only by the ``lno_true`` encoder.
    """

    def __init__(self, spec: ProxySpec, X: np.ndarray, U: np.ndarray, H: Optional[np.ndarray],
                 seed: int = 0, cache_size: int = 64, adjacency: Optional[np.ndarray] = None):
        spec.validate()
        self.spec, self.X, self.U, self.H, self.seed = spec, X, U, H, int(seed)
        self.n, self.d = X.shape
        q = 0 if H is None else H.shape[1]
        if spec.kind == "none":
            self.k = 0
        elif spec.kind == "xproj":
            self.k = q
        else:
            self.k = resolve_k(spec.k, q, self.d)
        if spec.kind in _TRUTH_KINDS and H is None:
            raise ValueError(f"proxy kind '{spec.kind}' needs the true H")
        self.encoder = spec.encoder if spec.uses_encoder else "insample"
        self.pair_dependent = self.encoder in PAIR_ENCODERS
        self.info: Dict[str, float] = {}
        self._nbrs: Optional[List[np.ndarray]] = None
        if self.encoder in ("lno_true", "lno_est"):
            self._nbrs = self._neighbourhoods(adjacency)
        self._val_losses: List[float] = []
        self._models: Dict = {}                   # neural encoders by key, for the posterior variance
        self._struct_sigma: Dict = {}             # struct: posterior covariance by key
        self._cache: "OrderedDict[Key, np.ndarray]" = OrderedDict()
        self._cache_size = cache_size
        rng = np.random.default_rng([self.seed, 101])
        self._block_of = rng.permutation(self.d) % max(1, min(spec.blocks, self.d))
        self._Q = _random_orthogonal(self.k, rng) if self.k else None
        self._M = (self._Q * rng.uniform(0.5, 2.0, self.k)) if self.k else None
        self._noise = rng.standard_normal((self.n, max(self.k, q))) if spec.kind == "noisy_oracle" else None
        self._extra = rng.standard_normal((self.n, max(self.k - q, 0))) if spec.kind == "oracle" else None
        if self.encoder == "lpo_blocks":          # train every block encoder up front
            for key in self.all_keys():
                self.get(key)
        elif self.encoder not in _PER_PAIR:       # one block for every pair: build it now
            self.get(())

    # -- keys -------------------------------------------------------------------------------------
    def _neighbourhoods(self, adjacency: Optional[np.ndarray]) -> List[np.ndarray]:
        """Neighbours of each X_j in the true (lno_true) or naive-PC (lno_est) X-X skeleton."""
        if self.encoder == "lno_true":
            if adjacency is None:
                raise ValueError("encoder 'lno_true' needs the true X-X adjacency (build_proxy(..., adjacency=))")
            A = np.asarray(adjacency) != 0
        else:
            from .citests import CITester
            from .learners import pc_always
            A = pc_always(CITester(self.X, None), alpha=0.01, max_k=3, footprints=False,
                          orient_edges=False).adj != 0
        A = A | A.T
        np.fill_diagonal(A, False)
        self.info["lno_mean_neighbours"] = float(A.sum(1).mean())
        self._lno_calls = self._lno_fallbacks = 0
        return [np.flatnonzero(A[j]) for j in range(self.d)]

    def _lno_key(self, core: Tuple[int, ...]) -> Key:
        excl = set(core)
        for j in core:
            excl.update(int(v) for v in self._nbrs[j])
        self._lno_calls += 1
        if self.d - len(excl) < self.k + 2:       # too few features left: leave the pair out only
            self._lno_fallbacks += 1
            excl = set(core)
        self.info["lno_fallback"] = self._lno_fallbacks / self._lno_calls
        return tuple(sorted(excl))

    def pair_key(self, i: int, j: int) -> Key:
        if self.encoder == "lpo_exact":
            return tuple(sorted((int(i), int(j))))
        if self.encoder == "lpo_blocks":
            bl = {self._block_of[i], self._block_of[j]}
            return tuple(int(v) for v in np.flatnonzero(np.isin(self._block_of, list(bl))))
        if self._nbrs is not None:
            return self._lno_key((int(i), int(j)))
        return ()

    def node_key(self, j: int) -> Key:
        if self.encoder == "lpo_exact":
            return (int(j),)
        if self.encoder == "lpo_blocks":
            return tuple(int(v) for v in np.flatnonzero(self._block_of == self._block_of[j]))
        if self._nbrs is not None:
            return self._lno_key((int(j),))
        return ()

    def all_keys(self) -> List[Key]:
        if self.encoder == "lpo_blocks":
            B = sorted(set(self._block_of.tolist()))
            groups = [[b] for b in B] + [list(c) for c in itertools.combinations(B, 2)]
            return [tuple(int(v) for v in np.flatnonzero(np.isin(self._block_of, g))) for g in groups]
        if self.encoder in _PER_PAIR:
            keys = [self.node_key(j) for j in range(self.d)] + \
                   [self.pair_key(i, j) for i, j in itertools.combinations(range(self.d), 2)]
            return list(dict.fromkeys(keys))
        return [()]

    def metric_keys(self, max_keys: int = 10) -> List[Key]:
        """Keys whose blocks are scored by the latent metrics (one per feature group)."""
        if not self.pair_dependent:
            return [()]
        keys = sorted({self.node_key(j) for j in range(self.d)})
        if len(keys) > max_keys:
            idx = np.random.default_rng([self.seed, 5]).choice(len(keys), max_keys, replace=False)
            keys = [keys[i] for i in sorted(idx)]
        return keys

    # -- blocks -----------------------------------------------------------------------------------
    def get(self, key: Key = ()) -> np.ndarray:
        key = tuple(key)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        Z = self._transform(self._compute(key))
        self._cache[key] = Z
        # linear blocks are cheap to recompute; trained (neural) blocks are never evicted
        if len(self._cache) > self._cache_size and self.encoder != "lpo_blocks" and self.spec.kind not in NEURAL:
            self._cache.popitem(last=False)
        if self._val_losses:
            self.info["heldout_neg_elbo"] = float(np.mean(self._val_losses))
        return Z

    def _compute(self, key: Key) -> np.ndarray:
        s, k = self.spec, self.k
        if s.kind == "none":
            return np.zeros((self.n, 0))
        H = self.H
        if s.kind == "oracle":
            Z = H[:, :k]
            return np.column_stack([Z, self._extra]) if self._extra is not None and self._extra.shape[1] else Z
        if s.kind == "noisy_oracle":
            sd = np.sqrt(1.0 / s.r2 - 1.0)
            q = H.shape[1]
            Z = H[:, :min(k, q)] + sd * H[:, :min(k, q)].std(0) * self._noise[:, :min(k, q)]
            if k > q:
                Z = np.column_stack([Z, self._noise[:, q:k]])
            return Z
        keep = np.setdiff1d(np.arange(self.d), np.asarray(key, dtype=int))
        Xk = self.X[:, keep]
        if self.encoder != "crossfit":
            return self._fit(Xk, self.U, np.arange(self.n), tag=key)(Xk, self.U)
        # K-fold over rows. Each fold model has its own latent coordinates (sign, order, scale), so every
        # fold is mapped linearly onto the coordinates of fold 0's model, using rows both were trained on.
        folds = _folds(self.n, s.folds, self.seed)
        encs = [self._fit(Xk[folds != f], self.U[folds != f], np.flatnonzero(folds != f), tag=f)
                for f in range(s.folds)]
        ref = encs[0](Xk, self.U)
        Z = np.zeros((self.n, k))
        for f, enc in enumerate(encs):
            te = folds == f
            Zf = enc(Xk, self.U)
            if f:
                anchor = (folds != 0) & (folds != f)
                Zf = _ols_predict(Zf, _ols_fit(Zf[anchor], ref[anchor]))
            Z[te] = Zf[te]
        return Z

    # -- posterior information, for the covariance correction (RQ1) ------------------------------
    def posterior(self, key: Key = ()):
        """``(Z, Sigma, error)`` for the covariance correction of the CI tests, or ``None``.

        ``Z`` is the block in the coordinates where ``Sigma`` is expressed (an invertible linear map of
        ``get(key)``, which Fisher-z ignores). ``error`` says how ẑ relates to H:

        ``classical``  ẑ = H + noise independent of X (noisy oracle): Sigma is the noise covariance;
        ``posterior``  ẑ = E[H | X without ``key``], H = ẑ + error, error uncorrelated with the features the
                       encoder saw (xproj; probabilistic PCA): Sigma is the posterior covariance.

        Only for the linear kinds, without transform.
        """
        s, key = self.spec, tuple(key)
        if self.spec.transform != "none" or self.k == 0:
            return None
        if s.kind == "noisy_oracle":
            q = min(self.k, self.H.shape[1])
            if self.k > q:
                return None
            var = (1.0 / s.r2 - 1.0) * self.H[:, :q].var(0)
            return self.get(key), np.diag(var), "classical"
        keep = np.setdiff1d(np.arange(self.d), np.asarray(key, dtype=int))
        Xk = self.X[:, keep]
        if s.kind == "xproj":
            Z = self.get(key)
            R = self.H - Z
            return Z, np.cov(R, rowvar=False).reshape(self.k, self.k), "posterior"
        if s.kind == "pca":
            # probabilistic PCA (Tipping & Bishop): W = V_k (L_k - s2 I)^(1/2), posterior mean M^-1 W' x,
            # posterior covariance s2 M^-1 with M = W'W + s2 I
            mu, sd = Xk.mean(0), Xk.std(0) + 1e-12
            Xs = (Xk - mu) / sd
            w, V = np.linalg.eigh(np.cov(Xs, rowvar=False))
            w, V = w[::-1], V[:, ::-1]
            k = self.k
            s2 = float(w[k:].mean()) if len(w) > k else 1e-6
            W = V[:, :k] * np.sqrt(np.maximum(w[:k] - s2, 1e-9))
            M = W.T @ W + s2 * np.eye(k)
            Minv = np.linalg.inv(M)
            return Xs @ W @ Minv, s2 * Minv, "posterior"
        if s.kind in NEURAL and self.encoder in ("insample", "lpo_blocks", "lpo_exact") and key in self._models:
            import torch
            model = self._models[key]
            Uk = self.U if s.kind == "ivae" else np.zeros((self.n, 0), np.float32)
            with torch.no_grad():
                mean, var = model.encoder_params(torch.tensor(Xk, dtype=torch.float32),
                                                 torch.tensor(np.asarray(Uk, np.float32)))
            # mean over rows of the (diagonal) posterior covariance: E[Cov(H | x, u)]
            return mean.numpy(), np.diag(var.numpy().mean(0)), "posterior"
        if s.kind == "struct":
            return self.get(key), self._struct_sigma[key], "posterior"
        if s.kind == "fa":
            fa = _fa_fit(Xk, self.k, self.seed)
            W, psi = fa.components_.T, fa.noise_variance_
            return fa.transform(Xk), np.linalg.inv(np.eye(self.k) + W.T @ (W / psi[:, None])), "posterior"
        return None

    def _fit(self, Xtr: np.ndarray, Utr: np.ndarray, rows: np.ndarray, tag):
        """Fit the encoder on (Xtr, Utr) (rows ``rows`` of the data); return ``encode(X, U) -> Z``."""
        s, k = self.spec, self.k
        if s.kind == "xproj":
            beta = _ols_fit(Xtr, self.H[rows])
            return lambda X, U: _ols_predict(X, beta)
        if s.kind == "pca":
            fit = _pca_fit(Xtr, k)
            return lambda X, U: _pca_apply(X, fit)
        if s.kind == "fa":
            fa = _fa_fit(Xtr, k, self.seed)
            return lambda X, U: fa.transform(X)
        if s.kind == "struct":
            mu = Xtr.mean(0)
            C = np.cov(Xtr, rowvar=False)
            if s.noise == "oracle":
                Hc = self.H[rows] - self.H[rows].mean(0)
                B = np.linalg.lstsq(Hc, Xtr - mu, rcond=None)[0]
                Omega = np.cov(Xtr - mu - Hc @ B, rowvar=False)
            elif s.noise == "lrps":
                Omega = _lrps_noise_cov(Xtr, s.alpha, s.beta)
            else:
                Omega = np.linalg.inv(_glasso_em(Xtr, Utr, k, s.alpha, self.seed))
            Zmap, Sigma = _struct_posterior(C, Omega, k)
            self._struct_sigma[tag] = Sigma
            return lambda X, U: (X - mu) @ Zmap
        # neural
        from ..failure_modes.runner import build_configs
        from ..failure_modes.grid import BUILTIN_PRESETS
        from ..training import encode_latents, train_ivae
        preset = BUILTIN_PRESETS[s.preset]
        preset = {"model": {**preset.get("model", {}), **s.model},
                  "training": {**preset.get("training", {}), **s.training}}
        seed = int(self.seed * 1000 + (zlib.crc32(repr(tag).encode()) % 997 if not isinstance(tag, int) else tag))
        mc, tc = build_configs(preset, k, seed)
        ivae = s.kind == "ivae"
        res = train_ivae(Xtr, Utr if ivae else np.zeros((len(Xtr), 0), np.float32), mc, tc)
        self._val_losses.append(res.best_val_loss)
        model = res.model
        self._models[tag] = model
        return lambda X, U: encode_latents(model, X, U if ivae else np.zeros((len(X), 0), np.float32))

    def _transform(self, Z: np.ndarray) -> np.ndarray:
        t = self.spec.transform
        if t == "none" or Z.shape[1] == 0:
            return Z
        Zs = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
        if t == "rotate":
            return Zs @ self._Q
        g = np.sign(Zs) * np.abs(Zs) ** 1.5 + 0.5 * np.tanh(Zs)    # strictly increasing
        return g @ self._M


def build_proxy(spec: ProxySpec, X: np.ndarray, U: np.ndarray, H: Optional[np.ndarray] = None,
                seed: int = 0, adjacency: Optional[np.ndarray] = None) -> ProxyProvider:
    """Build the proxy described by ``spec`` on data ``(X, U)``. ``H`` is needed only for the
    truth-based kinds (``oracle``, ``noisy_oracle``, ``xproj``), ``adjacency`` (the true X-X
    skeleton) only for the ``lno_true`` encoder."""
    return ProxyProvider(spec, X, U, H, seed, adjacency=adjacency)
