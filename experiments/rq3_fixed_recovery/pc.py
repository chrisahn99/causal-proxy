"""PC-stable skeleton and finite-sample controls. Only NumPy required."""
from functools import lru_cache
from itertools import combinations
from math import sqrt, tanh
from statistics import NormalDist

import numpy as np

ALPHA = .01
DEPTH = 3
CRIT = NormalDist().inv_cdf(1 - ALPHA / 2)


def center(x):
    x = np.asarray(x, dtype=np.float64)
    return x - x.mean(0)


def basis(z):
    if np.linalg.matrix_rank(z) != z.shape[1]:
        raise ValueError("Rank-deficient controls")
    return np.linalg.qr(z, mode="reduced")[0]


def gram(x, z=None, variance=None, weight=1.):
    """Residual Gram or its covariance-corrected counterpart."""
    x = center(x)
    if z is None:
        return x.T @ x
    z = center(z)
    if not 0 <= weight <= 1 or len(z) != len(x):
        raise ValueError("Invalid weight or row count")
    if variance is None:
        u = basis(z)
        projected = (x.T @ u) @ (u.T @ x)
    else:
        variance = np.asarray(variance, dtype=float)
        if variance.shape != z.shape or np.min(variance) < 0:
            raise ValueError("Expected an n by q matrix of posterior variances")
        # Work with unbiased sample covariance throughout.
        zz = z.T @ z + (len(z) - 1) * np.diag(variance.mean(0))
        projected = (x.T @ z) @ np.linalg.solve(zz, z.T @ x)
    g = x.T @ x - weight * projected
    return (g + g.T) / 2


def cutoff(n, rank, level):
    if n <= rank + level + 3:
        raise ValueError("Insufficient degrees of freedom")
    return tanh(CRIT / sqrt(n - rank - level - 3))


def correlations(g):
    """Schur complements of one shared Gram. S is a sorted tuple of indices."""
    if not np.isfinite(g).all() or g.ndim != 2 or g.shape[0] != g.shape[1]:
        raise ValueError("Bad Gram")
    if np.min(np.diag(g)) <= 0:
        raise ValueError("Nonpositive variance")
    u = 1 / np.sqrt(np.diag(g))
    c = u[:, None] * g * u[None, :]

    @lru_cache(maxsize=2048)
    def rho(s):
        if not s:
            return c
        a = c[:, s]
        if len(s) == 1:
            m = c - a @ a.T
        else:
            m = c - a @ np.linalg.solve(c[np.ix_(s, s)], a.T)
        v = m.diagonal().copy()
        v[list(s)] = 1.
        if not np.isfinite(v).all() or min(v) < 1e-12:
            raise ValueError(f"Degenerate residual conditional on {s}")
        r = 1 / np.sqrt(v)
        return r[:, None] * m * r[None, :]

    return rho


def skeleton(g, n, rank=3, trace=None):
    """Freeze neighborhoods at each depth. Try both endpoints' conditioning sets."""
    rho = correlations(g)
    d = len(g)
    edges = set(combinations(range(d), 2))
    for k in range(DEPTH + 1):
        nb = [set() for _ in range(d)]
        for i, j in edges:
            nb[i].add(j)
            nb[j].add(i)
        if max(map(len, nb)) <= k:
            break
        threshold = cutoff(n, rank, k)
        for i, j in sorted(edges):
            if k:
                sets = set(combinations(sorted(nb[i] - {j}), k))
                sets.update(combinations(sorted(nb[j] - {i}), k))
                candidates = sorted(sets)
            else:
                candidates = [()]
            for s in candidates:
                r = rho(s)[i, j]
                if trace is not None:
                    trace[i, j, s] = float(r)
                if abs(r) <= threshold:
                    edges.remove((i, j))
                    break
    rho.cache_clear()
    return edges


def score(edges, truth):
    tp = len(edges & truth)
    fp, fn = len(edges - truth), len(truth - edges)
    return dict(f1=2 * tp / max(1, len(edges) + len(truth)),
                precision=tp / max(1, len(edges)), recall=tp / max(1, len(truth)),
                tp=tp, fp=fp, fn=fn, shd=fp + fn)


def distance(a, b):
    return len(a ^ b) / max(1, len(a | b))


def vote(graphs):
    if len(graphs) != 3:
        raise ValueError("Expected three graphs")
    a, b, c = graphs
    return (a & b) | (a & c) | (b & c)


def rotate(h, z, rng):
    """Replace the joint residual frame of ALL encoders with a Haar frame.

    Given D=[1,H] and E=(I-P_D)Z=QR, return P_D Z + Q_new R. Even for a
    rank-deficient E the column Gram is preserved. The Gaussian draw never
    sees X. This is a simulation-only control, not a fitted representation.
    """
    n, p = z.shape
    d = np.column_stack((np.ones(n), h))
    if n < p + d.shape[1]:
        raise ValueError("Insufficient orthogonal complement")
    u = basis(d)
    fitted = u @ (u.T @ z)
    _, r = np.linalg.qr(z - fitted, mode="reduced")
    noise = rng.normal(size=z.shape)
    q, signs = np.linalg.qr(noise - u @ (u.T @ noise), mode="reduced")
    # Positive diagonal convention for a uniform orthonormal frame.
    q *= np.where(np.diag(signs) < 0, -1., 1.)
    result = fitted + q @ r
    old, new = np.column_stack((d, z)), np.column_stack((d, result))
    err = np.max(np.abs(old.T @ old - new.T @ new)) / n
    if not np.isfinite(err) or err > 1e-8:
        raise ArithmeticError(f"Moment drift: {err}")
    return result, float(err)


def probe(zcal, hcal):
    return np.linalg.lstsq(np.c_[np.ones(len(zcal)), zcal], hcal, rcond=None)[0]


def r2(z, h, coef):
    errors = h - np.c_[np.ones(len(z)), z] @ coef
    return 1 - np.sum(errors**2, 0) / np.sum(center(h)**2, 0)
