"""Independent second measurements, without mixing subjects or refitting Z."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from evaluate import check_case
from pc import gram, rotate, score, skeleton
from study import fresh_plan, read_csv, save_csv
from summarize import bootstrap


def second_view(h, b, loadings, rng):
    """Repeat the SEM in the same environment with new independent noise."""
    if np.any(np.tril(b)):
        raise ValueError("This simulator requires topological column order")
    x = h @ loadings + rng.normal(size=(len(h), len(b)))
    for j in range(len(b)):
        x[:, j] += x[:, :j] @ b[:j, j]
    return x


def one(job):
    case, folder = job
    t = case["task"]
    with np.load(folder / f"{t:04d}.npz", allow_pickle=False) as ff:
        a = {name: ff[name] for name in ff.files}
    truth = check_case(case, a, True)
    rows = []
    for rep in range(1, 6):
        rng = np.random.default_rng([81219, t, rep])
        copy = second_view(a["H"], a["B"], a["L"], rng)
        for n in (300, 1200):
            x, h = copy[:n], a["H"][:n]
            # Use the same external proxy and residual rotations as evaluate.py.
            coords = [20261219, 1, t, n]
            ext = h + np.random.default_rng(coords + [0]).normal(size=h.shape)
            z = np.column_stack([*a["iVAE"][:, :n], ext])
            zrot, _ = rotate(h, z, np.random.default_rng(coords + [rep]))
            views = dict(X=[None], H=[h], external=[ext], iVAE=np.hsplit(z[:, :9], 3),
                         iVAE_rot=np.hsplit(zrot[:, :9], 3))
            for name, blocks in views.items():
                for member, block in enumerate(blocks):
                    est = skeleton(gram(x, block), n, 0 if block is None else 3)
                    rows.append(dict(**case, n=n, rep=rep, method=name, member=member,
                                     **score(est, truth)))
    return rows


def summarize(out):
    base = read_csv(out / "fresh" / "worlds.csv")
    twins = read_csv(out / "twins.csv")
    keys = sorted((c["family"], c["d"], c["world"]) for c in fresh_plan())
    ix = bootstrap(keys)
    summaries, worlds = [], []
    for n in (300, 1200):
        names = ("X", "H", "external", "iVAE", "iVAE_rot")
        by_key = {(f, d, w, name): [] for f, d, w in keys for name in names}
        original = {(r["family"], int(r["d"]), int(r["world"]), r["method"]): float(r["f1"])
                    for r in base if int(r["n"]) == n}
        seen = set()
        for r in twins:
            if int(r["n"]) != n:
                continue
            k = (r["family"], int(r["d"]), int(r["world"]), r["method"])
            indices = (k, int(r["rep"]), int(r["member"]))
            if (indices in seen or indices[1] not in range(1, 6) or
                    indices[2] not in range(3 if k[-1].startswith("iVAE") else 1)):
                raise ValueError("Duplicate or unexpected second-view row")
            seen.add(indices)
            by_key[k].append(float(r["f1"]))
        for k, v in by_key.items():
            if len(v) != (15 if k[-1].startswith("iVAE") else 5):
                raise ValueError(k)
        stats = {}
        for name in names:
            vals = np.array([np.mean(by_key[(*k, name)]) for k in keys])
            stats[name] = vals
            stats[name + "_change"] = vals - np.array([original[(*k, name)] for k in keys])
        stats["net_of_X"] = stats["iVAE_change"] - stats["X_change"]
        stats["rotation_on_twin"] = stats["iVAE_rot"] - stats["iVAE"]
        stats["twin_vs_original_rotation"] = stats["iVAE"] - np.array(
            [original[(*k, "iVAE_rot")] for k in keys])
        for name, v in stats.items():
            lo, hi = np.quantile(v[ix].mean(1), [.025, .975])
            summaries.append(dict(n=n, measure=name, worlds=len(v), mean=v.mean(), low=lo, high=hi,
                                  positive=int((v > 1e-12).sum())))
        for j, (f, d, w) in enumerate(keys):
            worlds.append(dict(family=f, d=d, world=w, n=n, **{k: v[j] for k, v in stats.items()}))
    save_csv(out / "twin_summary.csv", summaries)
    save_csv(out / "twin_worlds.csv", worlds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache", type=Path, help="Omit to summarize the existing tables")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.cache:
        jobs = [(case, args.cache) for case in fresh_plan()]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = [r for result in pool.map(one, jobs) for r in result]
        save_csv(args.out / "twins.csv", rows)
    summarize(args.out)
