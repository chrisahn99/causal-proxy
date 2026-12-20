"""Interpolate Gaussian innovations, not representations. Secondary exploration."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from evaluate import check_case
from pc import gram, score, skeleton
from study import design, fresh_plan, read_csv, save_csv
from summarize import bootstrap
from twin import second_view

GRID = (0., .25, .50, .75, 1.)


def coupled(common, first, second, r):
    # This is exactly E(r)=r E1 + sqrt(1-r^2) E2 followed by (I-B)^(-1).
    if not 0 <= r <= 1:
        raise ValueError("Invalid correlation")
    return common + r * (first - common) + np.sqrt(1 - r*r) * (second - common)


def one(job):
    case, folder = job
    t = case["task"]
    with np.load(folder / f"{t:04d}.npz", allow_pickle=False) as ff:
        a = {name: ff[name] for name in ff.files}
    truth = check_case(case, a, True)
    full, h, _, b, loadings = design.sample(case)
    x = full[-1200:]
    h = h[-1200:]
    np.testing.assert_array_equal(h, a["H"])
    train = full[:1700]
    np.testing.assert_allclose((x - train.mean(0)) / train.std(0), a["X"], atol=1e-10)
    common = np.linalg.solve((np.eye(len(b)) - b).T, (h @ loadings).T).T
    rows = []
    for rep in range(1, 6):
        other = second_view(h, b, loadings, np.random.default_rng([81219, t, rep]))
        for r in GRID:
            if r == 1 and rep > 1:
                continue  # identical first view
            y = coupled(common, x, other, r)
            for n in (300, 1200):
                for name, zs in [("X", [None]), ("iVAE", a["iVAE"][:, :n])]:
                    for k, z in enumerate(zs):
                        graph = skeleton(gram(y[:n], z), n, 0 if z is None else 3)
                        rows.append(dict(**case, n=n, rep=rep, r=r, method=name, member=k,
                                         **score(graph, truth)))
    return rows


def summarize(out):
    rows = read_csv(out / "coupling.csv")
    keys = sorted((c["family"], c["d"], c["world"]) for c in fresh_plan())
    ix = bootstrap(keys)
    checks = {}
    for label, src in ((0., "twins.csv"), (1., "fresh/graphs.csv")):
        for a in read_csv(out / src):
            if a["method"] in ("X", "iVAE"):
                checks[label, a["task"], a["n"], a["method"], max(1, int(a["rep"])), a["member"]] = a
    values = {}
    for row in rows:
        r, rep = float(row["r"]), int(row["rep"])
        if r in (0., 1.):
            old = checks.pop((r, row["task"], row["n"], row["method"], rep, row["member"]))
            if any(row[k] != old[k] for k in ("tp", "fp", "fn")):
                raise ValueError("Endpoint counts changed")
        k = (row["family"], int(row["d"]), int(row["world"]), int(row["n"]), r, row["method"])
        values.setdefault(k, []).append([float(row[m]) for m in ("f1", "fp", "fn")])
    if checks:
        raise ValueError("Unverified endpoints")
    summaries, worlds = [], []
    for n in (300, 1200):
        for r in GRID:
            current = {}
            for method in ("X", "iVAE"):
                groups = [values[(*key, n, r, method)] for key in keys]
                expected = (1 if method == "X" else 3) * (1 if r == 1 else 5)
                if any(len(g) != expected for g in groups):
                    raise ValueError("Incomplete coupling experiment")
                current[method] = np.mean(groups, 1)
            current["difference"] = current["iVAE"] - current["X"]
            for method, matrix in current.items():
                lo, hi = np.quantile(matrix[ix, 0].mean(1), [.025, .975])
                summaries.append(dict(n=n, r=r, method=method, worlds=len(keys), f1=matrix[:, 0].mean(),
                                      low=lo, high=hi, fp=matrix[:, 1].mean(), fn=matrix[:, 2].mean()))
                for (f, d, w), (f1, fp, fn) in zip(keys, matrix):
                    worlds.append(dict(family=f, d=d, world=w, n=n, r=r, method=method,
                                       f1=f1, fp=fp, fn=fn))
    save_csv(out / "coupling_summary.csv", summaries)
    save_csv(out / "coupling_worlds.csv", worlds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.cache:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = [r for part in pool.map(one, [(c, args.cache) for c in fresh_plan()]) for r in part]
        save_csv(args.out / "coupling.csv", rows)
    summarize(args.out)
