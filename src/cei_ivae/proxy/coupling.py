"""
Interventions on the *residual coupling* of a proxy: how the part of ẑ that H does not explain co-varies with X.

Write ẑ = F + R with F the projection of ẑ on D = [1, H, u] (u only when the CI tests condition on it). Then
:func:`dose` returns

    Z(t) = F + t R + sqrt(1 - t^2) R0,      R0 orthogonal to [D, X, R],  R0'R0 = R'R,

so t = 1 is the native block, **t = -1 its reflection F - R**, and t = 0 the zero-coupling control. For every t the
second moments of (D, Z) are unchanged: hence R^2(H | ẑ) is too. Cov(X, R | D) is multiplied by t, so the squared
leakage of every pair is multiplied by t^2 and is the same at t and -t. Only the *sign* of the coupling differs
between native and reflected.

These controls need the true H: they are instruments, never methods. They act on linear (second-moment) quantities;
zero coupling is not independence.

:class:`BlockProvider` holds the blocks of any proxy (one per leave-pair-out key) with their posterior covariances,
so one trained encoder serves every arm, and can be written to disk and reloaded without retraining.

:func:`signed_decomposition` splits the error of one linear query into its signed parts (see its docstring).
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np

Key = Tuple[int, ...]


# ----------------------------------------------------------------------------
# linear algebra
# ----------------------------------------------------------------------------
def _basis(A: np.ndarray) -> np.ndarray:
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    return U[:, s > s[0] * max(A.shape) * np.finfo(float).eps]


def base_design(H: np.ndarray, ctx: Optional[np.ndarray] = None) -> np.ndarray:
    """D = [1, H, ctx]. Give ``ctx`` exactly when the CI tests condition on it."""
    parts = [np.ones(len(H)), H] + ([ctx] if ctx is not None and ctx.shape[1] else [])
    return np.column_stack(parts)


def polynomial_basis(H: np.ndarray, degree: int = 3) -> np.ndarray:
    """All monomials of the columns of H up to ``degree`` (standardised), H itself first."""
    Hs = (H - H.mean(0)) / H.std(0)
    cols = [Hs[:, list(c)].prod(1) for g in range(1, degree + 1)
            for c in itertools.combinations_with_replacement(range(H.shape[1]), g)]
    B = np.column_stack(cols)
    return (B - B.mean(0)) / B.std(0)


class Coupler:
    """``Coupler(X, H, ctx)(Z, t)`` -> Z(t). The bases of D and [D, X] are computed once.

    In nonlinear worlds R still contains nonlinear functions of H, which are confounder signal, not coupling to the
    innovations of X. Pass ``polynomial_basis(H)`` as ``H`` there: D then also holds the monomials, and everything
    listed in the module docstring still holds, since [1, H] is in the span of D."""

    def __init__(self, X: np.ndarray, H: np.ndarray, ctx: Optional[np.ndarray] = None, seed: int = 0):
        self.X, self.D, self.seed = np.asarray(X, float), base_design(H, ctx), int(seed)
        self.Qd = _basis(self.D)
        self.Qdx = _basis(np.column_stack([self.D, self.X]))
        self.Xr = self.X - self.Qd @ (self.Qd.T @ self.X)

    def split(self, Z: np.ndarray):
        F = self.Qd @ (self.Qd.T @ Z)
        return F, Z - F

    def __call__(self, Z: np.ndarray, t: float) -> np.ndarray:
        if not -1 <= t <= 1:
            raise ValueError("the dose t must lie in [-1, 1]")
        F, R = self.split(np.asarray(Z, float))
        if abs(t) == 1:
            return F + t * R
        Rx = R - self.Qdx @ (self.Qdx.T @ R)
        Q0 = np.column_stack([self.Qdx, _basis(Rx)]) if np.abs(Rx).max() > 1e-10 else self.Qdx
        if len(Z) - Q0.shape[1] < Z.shape[1]:
            raise ValueError("too few rows for the orthogonal control")
        G = np.random.default_rng([self.seed, 1729]).standard_normal(Z.shape)
        for _ in range(2):                              # twice: numerical orthogonality
            G = G - Q0 @ (Q0.T @ G)
        _, s, Vt = np.linalg.svd(R, full_matrices=False)
        R0 = np.linalg.qr(G)[0] @ (s[:, None] * Vt)
        return F + t * R + np.sqrt(1 - t * t) * R0

    # -- what the intervention keeps ------------------------------------------------------------
    def recovery_r2(self, Z: np.ndarray, H: np.ndarray) -> float:
        Zc = np.column_stack([np.ones(len(Z)), Z])
        res = H - Zc @ np.linalg.lstsq(Zc, H, rcond=None)[0]
        return float(np.mean(1 - res.var(0) / H.var(0)))

    def leakage(self, Z: np.ndarray, pairs: Optional[Sequence[Tuple[int, int]]] = None) -> np.ndarray:
        """R^2(ẑ | D, X_a, X_b) - R^2(ẑ | D), averaged over the columns of ẑ, for every pair (or ``pairs``)."""
        d = self.X.shape[1]
        ij = np.array(list(itertools.combinations(range(d), 2)) if pairs is None else list(pairs))
        i, j = ij[:, 0], ij[:, 1]
        Zc = Z - Z.mean(0)
        B = (self.Xr.T @ self.split(Z)[1]) / np.linalg.norm(Zc, axis=0)
        Q = self.Xr.T @ self.Xr
        det = Q[i, i] * Q[j, j] - Q[i, j] ** 2
        fit = (Q[j, j][:, None] * B[i] ** 2 + Q[i, i][:, None] * B[j] ** 2 - 2 * Q[i, j][:, None] * B[i] * B[j])
        return (fit / det[:, None]).mean(1)

    def moment_errors(self, Z: np.ndarray, Zt: np.ndarray, t: float, H: np.ndarray) -> Dict[str, float]:
        """Largest violations of the identities the intervention must satisfy (all should be ~1e-12)."""
        n = len(Z)
        R, Rt = self.split(Z)[1], self.split(Zt)[1]
        return dict(err_gram=float(np.abs(Zt.T @ Zt - Z.T @ Z).max() / n),
                    err_design=float(np.abs(self.D.T @ (Zt - Z)).max() / n),
                    err_coupling=float(np.abs(self.Xr.T @ Rt - t * (self.Xr.T @ R)).max() / n),
                    err_r2=abs(self.recovery_r2(Zt, H) - self.recovery_r2(Z, H)),
                    err_leak=float(np.abs(self.leakage(Zt) - t * t * self.leakage(Z)).max()))


# ----------------------------------------------------------------------------
# blocks as data
# ----------------------------------------------------------------------------
class BlockProvider:
    """The blocks of a proxy as plain arrays; same interface as ``ProxyProvider`` for the CI tests.

    ``blocks[key]`` is the (n, k) block, ``sigma[key]`` its posterior covariance in the same coordinates (absent when
    the proxy has none), ``error`` its type (``posterior`` | ``classical``, see ``ProxyProvider.posterior``)."""

    def __init__(self, d: int, blocks: Dict[Key, np.ndarray], pair_keys: Dict[Tuple[int, int], Key],
                 sigma: Optional[Dict[Key, np.ndarray]] = None, error: str = "posterior", label: str = ""):
        self.d, self.blocks, self.pair_keys = d, blocks, pair_keys
        self.sigma, self.error, self.label = sigma or {}, error, label
        self.k = next(iter(blocks.values())).shape[1]
        self.pair_dependent = len(blocks) > 1

    def pair_key(self, i: int, j: int) -> Key:
        return self.pair_keys[(min(i, j), max(i, j))]

    def get(self, key: Key = ()) -> np.ndarray:
        return self.blocks[tuple(key)]

    def posterior(self, key: Key = ()):
        key = tuple(key)
        return (self.blocks[key], self.sigma[key], self.error) if key in self.sigma else None

    def map(self, fn: Callable[[Key, np.ndarray], np.ndarray], label: str = "") -> "BlockProvider":
        """New provider with ``fn(key, Z)`` as blocks. The posterior covariances are dropped."""
        return BlockProvider(self.d, {k: fn(k, Z) for k, Z in self.blocks.items()}, self.pair_keys,
                             label=label or self.label)

    def draw(self, seed: int = 0) -> "BlockProvider":
        """One posterior draw per row: mean + N(0, Sigma), the same underlying noise for every key."""
        if len(self.sigma) != len(self.blocks):
            raise ValueError("a posterior draw needs the posterior covariance of every block")
        n = len(next(iter(self.blocks.values())))
        E = np.random.default_rng([seed, 65537]).standard_normal((n, self.k))

        def f(key, Z):
            w, V = np.linalg.eigh(self.sigma[key])
            return Z + E @ (V * np.sqrt(np.maximum(w, 0))).T
        return self.map(f, self.label + "+draw")

    # -- disk -----------------------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        keys = list(self.blocks)
        ij = sorted(self.pair_keys)
        meta = dict(d=self.d, keys=[list(k) for k in keys], pairs=[list(p) for p in ij], error=self.error,
                    pair_block=[keys.index(self.pair_keys[p]) for p in ij], label=self.label,
                    has_sigma=[k in self.sigma for k in keys])
        arrays = {f"Z{m}": self.blocks[k].astype(np.float64) for m, k in enumerate(keys)}
        arrays.update({f"S{m}": self.sigma[k] for m, k in enumerate(keys) if k in self.sigma})
        tmp = path.with_name("." + path.stem + ".tmp.npz")
        np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **arrays)
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "BlockProvider":
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f["meta"]))
            keys = [tuple(k) for k in meta["keys"]]
            blocks = {k: f[f"Z{m}"] for m, k in enumerate(keys)}
            sigma = {k: f[f"S{m}"] for m, k in enumerate(keys) if meta["has_sigma"][m]}
        pk = {tuple(p): keys[m] for p, m in zip(meta["pairs"], meta["pair_block"])}
        return cls(meta["d"], blocks, pk, sigma, meta["error"], meta["label"])


def materialise(provider, label: str = "") -> BlockProvider:
    """All pair blocks of a ``ProxyProvider``, in the coordinates of its posterior covariance when it has one (an
    invertible linear map of ``get``, to which Fisher-z is invariant)."""
    pk = {(i, j): tuple(provider.pair_key(i, j)) for i, j in itertools.combinations(range(provider.d), 2)}
    blocks, sigma, error = {}, {}, "posterior"
    for key in dict.fromkeys(pk.values()):
        post = provider.posterior(key)
        if post is None:
            blocks[key] = np.asarray(provider.get(key), float)
        else:
            blocks[key], sigma[key], error = np.asarray(post[0], float), np.asarray(post[1], float), post[2]
    return BlockProvider(provider.d, blocks, pk, sigma, error, label)


def hybrid(base: BlockProvider, other: BlockProvider, pairs) -> BlockProvider:
    """``base`` for every tested pair except ``pairs``, which are tested given their block of ``other``."""
    swap = {(min(p), max(p)) for p in pairs}
    pk = {p: ((1, *other.pair_keys[p]) if p in swap else (0, *k)) for p, k in base.pair_keys.items()}
    src = {0: base, 1: other}
    out = BlockProvider(base.d, {k: src[k[0]].get(k[1:]) for k in dict.fromkeys(pk.values())}, pk, label=base.label)
    out.pair_dependent = True
    return out


def withheld_sets(dag: np.ndarray, how: str) -> Dict[Tuple[int, int], Key]:
    """What the encoder may not see for each pair, read off the true X-X graph (an instrument, not a method):
    ``lpo_neighbours`` the pair and its X-X neighbours, ``lpo_component`` the whole X-X components of the pair."""
    from scipy.sparse.csgraph import connected_components
    d, adj = len(dag), (np.asarray(dag) != 0) | (np.asarray(dag) != 0).T
    lab = connected_components(adj, directed=False)[1]
    near = [set(np.flatnonzero(lab == lab[i])) if how == "lpo_component" else {i, *np.flatnonzero(adj[i])}
            for i in range(d)]
    return {(i, j): tuple(sorted(int(v) for v in near[i] | near[j])) for i, j in itertools.combinations(range(d), 2)}


def linear_posterior(X: np.ndarray, X_ref: np.ndarray, H_ref: np.ndarray, encoder: str = "insample",
                     withheld: Optional[Dict[Tuple[int, int], Key]] = None) -> BlockProvider:
    """The linear posterior of H given X (``insample``) or X without the tested pair (``lpo_exact``), with
    coefficients and residual covariance estimated on *reference rows* and applied to ``X``.

    With many reference rows this is the exact linear posterior; unlike ``xproj`` its second-moment identities do not
    hold by construction in the evaluation sample. ``X_ref`` and ``X`` must be on the same scale. ``withheld`` gives the
    columns hidden from the encoder for each pair (see ``withheld_sets``)."""
    d, q = X.shape[1], H_ref.shape[1]
    mu, mh = X_ref.mean(0), H_ref.mean(0)
    C = np.cov(np.column_stack([X_ref, H_ref]), rowvar=False)
    pairs = list(itertools.combinations(range(d), 2))
    pk = withheld or {p: (p if encoder == "lpo_exact" else ()) for p in pairs}
    if max(map(len, pk.values())) > d - q:
        raise ValueError("a pair withholds almost every variable: use a sparser X-X graph")
    blocks, sigma = {}, {}
    for key in dict.fromkeys(pk.values()):
        keep = np.setdiff1d(np.arange(d), key)
        B = np.linalg.solve(C[np.ix_(keep, keep)], C[np.ix_(keep, range(d, d + q))])
        blocks[key] = mh + (X[:, keep] - mu[keep]) @ B
        sigma[key] = C[d:, d:] - C[np.ix_(range(d, d + q), keep)] @ B
    return BlockProvider(d, blocks, pk, sigma, "posterior", f"exact|{encoder}")


# ----------------------------------------------------------------------------
# signed decomposition of one linear query
# ----------------------------------------------------------------------------
def schur(C: np.ndarray, keep: Sequence[int], given: Sequence[int]) -> np.ndarray:
    keep, given = list(keep), list(given)
    if not given:
        return C[np.ix_(keep, keep)]
    return C[np.ix_(keep, keep)] - C[np.ix_(keep, given)] @ np.linalg.solve(C[np.ix_(given, given)],
                                                                          C[np.ix_(given, keep)])


def signed_decomposition(C: np.ndarray, pair: Sequence[int], h: Sequence[int], z: Sequence[int],
                         given: Sequence[int] = ()) -> Dict[str, np.ndarray]:
    """Error of the linear query X_a, X_b | ẑ, X_S against the same query given H, from a joint covariance ``C``.

    With everything partialled on ``given`` (= X_S and the context), Y = (X_a, X_b) = A H + E, V = Var(H), W = Var(ẑ),
    K = Cov(H, ẑ), L = Cov(E, ẑ), T = V - K W^-1 K':

        C_{Y.Z} - C_{Y.H} =  A T A'                      ``residual``  confounding ẑ misses (M1)
                            - A K W^-1 L' - L W^-1 K' A'  ``signed``    changes sign with L (the coupling)
                            - L W^-1 L'                   ``squared``   what a squared leakage score sees

    Returns the three 2x2 terms, the conditional covariances and partial correlations given H (``rho_h``), given ẑ
    (``rho_z``) and given ẑ with the signed term left out (``rho_unsigned``)."""
    y, h, z = list(pair), list(h), list(z)
    P = schur(C, y + h + z, given)
    a, b = len(y), len(y) + len(h)
    Cy, V, W = P[:a, :a], P[a:b, a:b], P[b:, b:]
    A = np.linalg.solve(V, P[a:b, :a]).T
    K = P[a:b, b:]
    L = P[:a, b:] - A @ K
    WiKt, WiLt = np.linalg.solve(W, K.T), np.linalg.solve(W, L.T)
    cross = A @ K @ WiLt
    out = dict(residual=A @ (V - K @ WiKt) @ A.T, signed=-(cross + cross.T), squared=-(L @ WiLt),
               cov_h=Cy - A @ V @ A.T, cov_z=Cy - P[:a, b:] @ np.linalg.solve(W, P[b:, :a]))
    out["cov_unsigned"] = out["cov_z"] - out["signed"]        # what recovery and squared leakage alone would predict
    for nm in ("h", "z", "unsigned"):
        M = out[f"cov_{nm}"]
        out[f"rho_{nm}"] = float(M[0, 1] / np.sqrt(M[0, 0] * M[1, 1]))
    return out
