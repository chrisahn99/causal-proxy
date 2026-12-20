"""Post-hoc cross-moment path at fixed sample covariances of (X,H) and (Z,H)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from coupling import GRID
from evaluate import check_case
from pc import basis, gram, score, skeleton
from study import design, fresh_plan, historical, read_csv, save_csv
from summarize import bootstrap


def exact_path(x, h, z, rng):
    """Replace only the residual cross-moment of X and Z given [1,H].

    W spans a subspace orthogonal to [1,H,X,Z]. The whole representation
    bank follows the same path. This construction needs the simulated H.
    """
    d = np.c_[np.ones(len(h)), h]
    u = basis(d)
    q = basis(np.c_[d, x, z])
    if len(h) < q.shape[1] + z.shape[1]:
        raise ValueError("Insufficient residual dimension")
    f = u @ (u.T @ z)
    e = z - f
    noise = rng.normal(size=z.shape)
    w = basis(noise - q @ (q.T @ noise))
    twin = w @ np.linalg.qr(e, mode="reduced")[1]
    bank = np.c_[d, z]
    for t in GRID:
        trial = f + t * e + np.sqrt(1 - t*t) * twin
        new = np.c_[d, trial]
        err = max(np.abs(new.T @ new - bank.T @ bank).max(),
                  np.abs(x.T @ trial - x.T @ (f + t * e)).max()) / len(h)
        if not np.isfinite(err) or err > 1e-8:
            raise ArithmeticError(err)
        yield t, trial, err


def one(job):
    source, case, path = job
    with np.load(path, allow_pickle=False) as ff:
        a = {name: ff[name] for name in ff.files}
    truth = check_case(case, a, source == "fresh")
    rows = []
    for n in (300, 1200):
        x, h = a["X"][:n], a["H"][:n]
        z = np.column_stack(a["iVAE"][:, :n].astype(float))
        rng = np.random.default_rng([54219, int(source == "fresh"), case["task"], n])
        for t, trial, err in exact_path(x, h, z, rng):
            for member, view in enumerate(np.hsplit(trial, 3)):
                graph = skeleton(gram(x, view), n)
                rows.append(dict(source=source, family=case["family"], d=case["d"], world=case["world"],
                                 draw=case["draw"], task=case["task"], n=n, t=t, member=member,
                                 error=err, **score(graph, truth)))
    return rows


def summarize(out, source):
    rows = read_csv(out / source / "fixed.csv")
    old = {(r["task"], r["n"], r["member"]): r
           for r in read_csv(out / source / "graphs.csv") if r["method"] == "iVAE"}
    ref = {(r["family"], r["d"], r["world"], int(r["n"])): float(r["f1"])
           for r in read_csv(out / source / "worlds.csv") if r["method"] == "X"}
    values = {}
    seen = set()
    for r in rows:
        t = float(r["t"])
        identity = r["task"], r["n"], r["member"]
        if not 0 <= float(r["error"]) <= 1e-8 or (t, identity) in seen or t not in GRID:
            raise ValueError("Invalid fixed path")
        seen.add((t, identity))
        if t == 1.:
            anchor = old.pop(identity)
            if any(anchor[k] != r[k] for k in ("tp", "fp", "fn")):
                raise ValueError("Original endpoint differs")
        key = r["family"], r["d"], r["world"], int(r["n"]), t
        values.setdefault(key, []).append(float(r["f1"]))
    if old:
        raise ValueError("Missing models")
    keys = sorted({k[:3] for k in ref})
    ix = bootstrap(keys)
    summaries, worlds = [], []
    for n in (300, 1200):
        baseline = np.array([ref[(*k, n)] for k in keys])
        for t in GRID:
            groups = [values[(*key, n, t)] for key in keys]
            if any(len(g) != (3 if source == "fresh" else 9) for g in groups):
                raise ValueError("Incomplete fixed path")
            v = np.mean(groups, 1)
            lo, hi = np.quantile((v-baseline)[ix].mean(1), [.025, .975])
            summaries.append(dict(source=source, n=n, t=t, worlds=len(v), f1=v.mean(),
                                  minus_X=(v-baseline).mean(), low=lo, high=hi))
            for (f, d, w), y in zip(keys, v):
                worlds.append(dict(source=source, family=f, d=d, world=w, n=n, t=t, f1=y))
    save_csv(out / source / "fixed_summary.csv", summaries)
    save_csv(out / source / "fixed_worlds.csv", worlds)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    for src, loc in (("fresh", args.cache), ("archive", args.archive)):
        if loc:
            if src == "archive":
                cases = design.tasks("main", "core")
                paths = historical(loc, [c["task"] for c in cases])
            else:
                cases = fresh_plan()
                paths = (loc / f'{c["task"]:04d}.npz' for c in cases)
            jobs = ((src, c, path) for c, path in zip(cases, paths))
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                rows = [r for part in pool.map(one, jobs) for r in part]
            save_csv(args.out / src / "fixed.csv", rows)
        if (args.out / src / "fixed.csv").is_file():
            summarize(args.out, src)
            print(src, "fixed path complete", flush=True)
