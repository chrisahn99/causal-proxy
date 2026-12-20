"""Competing explanations for a partially removed latent projection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from evaluate import check_case
from pc import gram, score, skeleton
from study import design, fresh_plan, historical, read_csv, save_csv
from summarize import bootstrap


def one(job):
    source, case, path = job
    with np.load(path, allow_pickle=False) as ff:
        a = {name: ff[name] for name in ff.files}
    truth = check_case(case, a, source == "fresh")
    if source == "fresh":
        train = design.sample(case)[0][:1700]
        _, _, axes = np.linalg.svd((train - train.mean(0)) / train.std(0), full_matrices=False)
        a["PCA"] = (a["X"] @ axes[:3].T)[None]
    rows = []
    rng = np.random.default_rng([81019, int(source == "fresh"), case["task"]])
    sham = rng.normal(size=(3, 1200, 3))
    for n in (300, 1200):
        x = a["X"][:n]
        g = gram(x)
        views = {"X": ([g], 0), "X_df3": ([g], 3)}
        for family in ("iVAE", "VAE", "PCA", "sham"):
            if family != "sham" and family not in a:
                continue
            blocks = sham if family == "sham" else a[family]
            for w in ([.25, .50, .75] if family == "iVAE" else [.50]):
                matrices = [gram(x, z[:n], weight=w) for z in blocks]
                views[f"{family}_{int(100*w)}"] = matrices, 3
        views["iVAE_50_df0"] = views["iVAE_50"][0], 0
        for name, (matrices, rank) in views.items():
            for j, matrix in enumerate(matrices):
                edges = skeleton(matrix, n, rank)
                rows.append(dict(source=source, family=case["family"], d=case["d"], world=case["world"],
                                 draw=case["draw"], task=case["task"], n=n, method=name,
                                 member=j, **score(edges, truth)))
    return rows


def summarize(out, source):
    rows = read_csv(out / source / "weight.csv")
    old = {(r["task"], r["n"], r["method"], r["member"]): r
           for r in read_csv(out / source / "graphs.csv") if r["method"] in ("X", "half")}
    values = {}
    seen = set()
    for r in rows:
        identity = (r["task"], r["n"], r["method"], r["member"])
        if r["source"] != source or identity in seen:
            raise ValueError("Invalid weight row")
        seen.add(identity)
        if r["method"] in ("X", "iVAE_50"):
            ref = old.pop((r["task"], r["n"], "X" if r["method"] == "X" else "half", r["member"]))
            if any(r[k] != ref[k] for k in ("tp", "fp", "fn")):
                raise ValueError("Primary run mismatch")
        k = (r["family"], int(r["d"]), int(r["world"]), int(r["n"]), r["method"])
        values.setdefault(k, []).append(float(r["f1"]))
    if old:
        raise ValueError("Missing comparisons with primary run")
    keys = sorted({k[:3] for k in values})
    ix = bootstrap(keys)
    summaries, worlds = [], []
    names = ["X", "X_df3", "iVAE_25", "iVAE_50", "iVAE_75", "iVAE_50_df0", "sham_50", "PCA_50"]
    if source == "archive":
        names.append("VAE_50")
    for n in (300, 1200):
        stats = {}
        for name in names:
            groups = [values[(*key, n, name)] for key in keys]
            expected = (1 if name in ("X", "X_df3", "PCA_50") else 3) * (3 if source == "archive" else 1)
            if any(len(g) != expected or not np.isfinite(g).all() for g in groups):
                raise ValueError(f"Incomplete weights: {name}")
            stats[name] = np.mean(groups, 1)
        for j, (f, d, w) in enumerate(keys):
            worlds.append(dict(source=source, family=f, d=d, world=w, n=n,
                               **{k: v[j] for k, v in stats.items()}))
        for name in names:
            for ref in ("", "X", "iVAE_50"):
                if ref == name:
                    continue
                v = stats[name] - (stats[ref] if ref else 0)
                lo, hi = np.quantile(v[ix].mean(1), [.025, .975])
                summaries.append(dict(source=source, n=n, method=name, reference=ref, worlds=len(v),
                                      f1=v.mean(), low=lo, high=hi))
    save_csv(out / source / "weight_summary.csv", summaries)
    save_csv(out / source / "weight_worlds.csv", worlds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    for src, loc in (("fresh", args.cache), ("archive", args.archive)):
        if loc:
            if src == "archive":
                cases = design.tasks("main", "core")
                paths = historical(loc, [c["task"] for c in cases])
            else:
                cases = fresh_plan()
                paths = (loc / f'{c["task"]:04d}.npz' for c in cases)
            jobs = ((src, c, p) for c, p in zip(cases, paths))
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                records = [r for part in pool.map(one, jobs) for r in part]
            save_csv(args.out / src / "weight.csv", records)
        if (args.out / src / "weight.csv").is_file():
            summarize(args.out, src)
            print(src, "weight analysis complete", flush=True)
