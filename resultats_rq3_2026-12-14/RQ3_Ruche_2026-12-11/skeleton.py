"""PC-stable on X, with a mandatory conditioning block in every CI query."""

from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata

ALPHA = .01
DEPTH = 3
PRIMARY = "shear_0.5"


def views(z, calibration):
    z, calibration = np.asarray(z, dtype=float), np.asarray(calibration, dtype=float)
    base = (z - calibration.mean(0)) / calibration.std(0)
    if not np.isfinite(base).all():
        raise ValueError("Nonfinite or constant latent on the calibration split")
    rotation = np.array([[.6, -.8, 0], [.8, .6, 0], [0, 0, 1]])
    result = {"native": base, "rotation": base @ rotation}
    for strength in (.1, .5):
        mono, shear = base.copy(), base.copy()
        mono[:, 0] += strength * base[:, 0] ** 3
        shear[:, 1] += strength * (base[:, 0] ** 2 - 1)
        result[f"monotone_{strength}"] = mono
        result[f"shear_{strength}"] = shear
    recovered = result[PRIMARY].copy()
    recovered[:, 1] -= .5 * (recovered[:, 0] ** 2 - 1)
    np.testing.assert_allclose(recovered, base, atol=1e-12, rtol=1e-12)
    result["inverse"] = recovered
    return result


def ci_test(x, z, method):
    n, d = x.shape
    if method == "kci":
        from causallearn.utils.cit import CIT

        model = CIT(np.column_stack((x, z)), "kci", approx=True, est_width="median")
        mandatory = list(range(d, d + z.shape[1]))

        @lru_cache(maxsize=None)
        def kernel(i, j, s):
            p = float(model(i, j, list(s) + mandatory))
            if not np.isfinite(p) or not 0 <= p <= 1:
                raise ValueError(f"Invalid KCI p-value for {(i, j, s)}: {p}")
            return p, None, None, None

        return kernel

    if method == "rankZ" and z.shape[1]:
        z = ndtri((rankdata(z, axis=0) - .5) / n)
    centered = x - x.mean(0)

    @lru_cache(maxsize=2048)
    def residual_correlations(s):
        controls = np.column_stack((z, centered[:, s]))
        if controls.shape[1] == 0:
            residuals, rank, condition = centered, 0, 1.
        else:
            controls -= controls.mean(0)
            norms = np.linalg.norm(controls, axis=0)
            if np.any(norms == 0):
                raise ValueError(f"Constant conditioning column with S={s}")
            q, singular, _ = np.linalg.svd(controls / norms, full_matrices=False)
            rank = int(np.sum(singular > singular[0] * max(controls.shape) * np.finfo(float).eps))
            if rank != controls.shape[1]:
                raise ValueError(f"Rank-deficient conditioning block with S={s}")
            residuals = centered - q @ (q.T @ centered)
            condition = float(singular[0] / singular[-1])
        norms = np.linalg.norm(residuals, axis=0)
        unit = residuals / np.maximum(norms, np.finfo(float).tiny)
        return unit.T @ unit, rank, condition, norms

    def fisher(i, j, s):
        correlations, rank, condition, norms = residual_correlations(s)
        if min(norms[i], norms[j]) <= 1e-12 or n <= rank + 3:
            raise ValueError(f"Degenerate Fisher query {(i, j, s)}")
        r = float(correlations[i, j])
        statistic = np.sqrt(n - rank - 3) * np.arctanh(np.clip(r, -1 + 1e-15, 1 - 1e-15))
        return float(2 * ndtr(-abs(statistic))), r, rank, condition

    return fisher


def pc(test, d, depth=DEPTH):
    edges = set(combinations(range(d), 2))
    trace = {}
    for level in range(depth + 1):
        neighbors = [set() for _ in range(d)]
        for i, j in edges:
            neighbors[i].add(j)
            neighbors[j].add(i)
        removed = set()
        queried = False
        for i, j in sorted(edges):
            candidates = set(combinations(sorted(neighbors[i] - {j}), level))
            candidates.update(combinations(sorted(neighbors[j] - {i}), level))
            for s in sorted(candidates):
                queried = True
                p, statistic, rank, condition = test(i, j, s)
                remove = p >= ALPHA
                trace[i, j, s] = (level, p, statistic, rank, condition, remove)
                if remove:
                    removed.add((i, j))
                    break
        edges -= removed
        if not queried:
            break
    return edges, trace


def compare(native_test, other_test, native_trace, other_trace):
    union = native_trace.keys() | other_trace.keys()
    for i, j, s in sorted(union, key=lambda query: (len(query[2]), query)):
        query = i, j, s
        p_a = native_trace[query][1] if query in native_trace else native_test(*query)[0]
        p_b = other_trace[query][1] if query in other_trace else other_test(*query)[0]
        yield dict(pair=[i, j], S=s, p_native=p_a, p_transform=p_b,
                   visited_native=query in native_trace, visited_transform=query in other_trace,
                   flip=(p_a < ALPHA) != (p_b < ALPHA))
