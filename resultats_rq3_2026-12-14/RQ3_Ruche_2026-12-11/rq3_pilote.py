"""Microbio RQ3 — paired local CI checks only. Python >=3.10, numpy, scipy.

No computation on import. Run --check before --run. The normal-score variant
transforms Z only. Its Fisher p-values are nominal, not guaranteed calibrated.
"""
import argparse
import csv
import json
import math
import platform
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
from scipy.special import ndtri
from scipy.stats import rankdata


def normal_scores(z):
    return ndtri((rankdata(z, axis=0, method="average") - 0.5) / len(z))


def residual(y, z):
    c = np.column_stack((np.ones(len(z)), z))
    if not np.isfinite(c).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite input")
    coef, _, rank, sv = np.linalg.lstsq(c, y, rcond=None)
    if rank != c.shape[1] or sv[0] / sv[-1] > 1e10:
        raise ValueError("singular or ill-conditioned conditioning block")
    return y - c @ coef


def fisher(x, z):
    df = len(x) - z.shape[1] - 3
    if df <= 0:
        raise ValueError("insufficient rows")
    e = residual(x, z)
    norms = np.linalg.norm(e, axis=0)
    if np.any(norms <= 1e-12 * np.maximum(1, np.linalg.norm(x, axis=0))):
        raise ValueError("degenerate residual")
    r = float((e[:, 0] / norms[0]) @ (e[:, 1] / norms[1]))
    if abs(r) >= 1:
        raise ValueError("perfect residual correlation")
    stat = math.sqrt(df) * math.atanh(r)
    return r, math.erfc(abs(stat) / math.sqrt(2))


def blocks(a, b):
    z = np.column_stack((a, b))
    yield "base", z
    yield "affine", z @ np.array([[1.0, 0.4], [-0.2, 1.1]]) + [2, -1]
    for label, g in [("mild", lambda t: t + 0.1*t**3),
                     ("moderate", lambda t: t + 0.5*t**3),
                     ("cube", lambda t: t**3)]:
        yield label + "_A", np.column_stack((g(a), b))
        yield label + "_B", np.column_stack((a, g(b)))
    yield "shear", np.column_stack((a, b + 0.5*a**2))


def check():
    rng = np.random.default_rng(76311)
    a, b, u, v = rng.normal(size=(4, 300))
    x = np.column_stack((a+u, a+b+v))
    z = np.column_stack((a, b))
    ref = fisher(x, z)
    for zz in [z, z[:, ::-1], z * [0.5, 3] + [4, -7],
               z @ np.array([[3., -4.], [4., 3.]])/5.,
               dict(blocks(a, b))["affine"], np.cbrt(z**3)]:
        np.testing.assert_allclose(fisher(x, zz), ref, rtol=0, atol=1e-10)
    for name, zz in blocks(a, b):
        if name.endswith(("_A", "_B")):
            np.testing.assert_array_equal(normal_scores(z), normal_scores(zz))
    try:
        fisher(x, np.column_stack((a, a)))
    except ValueError as exc:
        if "singular" not in str(exc):
            raise
    else:
        raise AssertionError("duplicate columns accepted")
    print("Projection, rank, inversion and singularity checks passed.")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def paired_ci(diff, rng):
    """Paired resampling, descriptive percentile interval for a difference."""
    x = np.asarray(diff, dtype=float)
    values = []
    for _ in range(40):
        values.extend(rng.choice(x, size=(50, len(x))).mean(axis=1))
    return np.quantile(values, [.025, .975]).tolist()


def run(args):
    start = time.perf_counter()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    data_seed, boot_seed = np.random.SeedSequence(args.seed).spawn(2)
    rng, brng = np.random.default_rng(data_seed), np.random.default_rng(boot_seed)
    groups, pairs = defaultdict(list), defaultdict(list)
    fields = "n rep beta method transform r p reject flip r2_h1 r2_h2".split()
    with (out/"trials.csv").open("x", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for n in (150, 300, 1000):
            for rep in range(args.reps):
                a, b, u, v = rng.normal(size=(4, n))
                h = np.column_stack((a+b, a-b))/math.sqrt(2)
                denom = ((h-h.mean(axis=0))**2).sum(axis=0)
                views = {}
                for name, raw in blocks(a, b):
                    for method, z in [("fisher", raw), ("rankZ", normal_scores(raw))]:
                        # Descriptive projection moments on synthetic oracle samples
                        # only. Never used for matching, training or choosing a test.
                        r2 = 1 - (residual(h, z)**2).sum(axis=0) / denom
                        views[method, name] = (z, r2)
                for beta in (0., 0.15, 0.4):
                    x = np.column_stack((a+u, a+b+beta*(a+u)+v))
                    decisions = {}
                    for (method, name), (z, r2) in views.items():
                        r, p = fisher(x, z)
                        hit = int(p < args.alpha)
                        decisions[method, name] = hit
                        flip = int(hit != decisions[method, "base"])
                        groups[n, beta, method, name].append((hit, flip, r, *r2))
                        w.writerow([n, rep, beta, method, name, r, p, hit, flip, *r2])
                    for method in ("fisher", "rankZ"):
                        for label in ("mild", "moderate", "cube"):
                            da = decisions[method, label+"_A"]
                            db = decisions[method, label+"_B"]
                            pairs[n, beta, method, label].append((da, db))
    summary = []
    for (n, beta, method, name), vals in groups.items():
        hit, flip, r, r1, r2 = np.mean(vals, axis=0)
        summary.append(dict(n=n, beta=beta, method=method, transform=name,
                            reps=len(vals), reject_rate=hit, flip_rate=flip,
                            mean_r=r, mean_r2_h1=r1, mean_r2_h2=r2))
    write_csv(out/"summary.csv", summary)
    paired = []
    for (n, beta, method, label), vals in pairs.items():
        da, db = np.array(vals).T
        d = da - db
        lo, hi = paired_ci(d, brng)
        paired.append(dict(n=n, beta=beta, method=method, family=label,
                           reps=len(vals), reject_A=da.mean(), reject_B=db.mean(),
                           delta_A_minus_B=d.mean(), discordance=np.abs(d).mean(),
                           n_A_only=int((d > 0).sum()), n_B_only=int((d < 0).sum()),
                           boot_lo=lo, boot_hi=hi))
    write_csv(out/"paired_ab.csv", paired)
    metadata = dict(seed=args.seed, reps=args.reps, alpha=args.alpha,
                    python=platform.python_version(), numpy=np.__version__,
                    scipy=scipy.__version__, elapsed_s=time.perf_counter()-start,
                    primary="n=300 beta=0 fisher moderate delta_A_minus_B",
                    note="Paired local tests only. Bootstrap intervals are descriptive.")
    (out/"settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(out.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--reps", type=int, default=500)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--out", type=Path, default=Path("pilote_v1"))
    opt = parser.parse_args()
    if not (0 < opt.alpha < 1) or opt.reps < 2 or opt.seed < 0:
        parser.error("require 0 < alpha < 1, reps >= 2 and seed >= 0")
    check()
    if opt.run:
        run(opt)
