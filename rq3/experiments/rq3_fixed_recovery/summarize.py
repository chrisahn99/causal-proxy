"""Audit completeness, aggregate within worlds, then bootstrap paired world means."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from study import HISTORY, design, fresh_plan, read_csv, save_csv

B = 5000
SEED = 191226
GRAPH = ("f1", "precision", "recall", "tp", "fp", "fn", "shd", "r2", "mse")
STABILITY = ("jaccard_distance", "shared_fp", "shared_fn")
CONTRASTS = [
    ("iVAE_rot", "iVAE"), ("external_rot", "external"), ("iVAE_rot", "X"),
    ("H", "X"), ("iVAE", "X"), ("vote", "iVAE"), ("vote", "X"),
    ("nodes", "iVAE"), ("nodes", "X"), ("half", "iVAE"), ("half", "X"),
    ("variance", "iVAE"), ("variance", "X"), ("variance", "half"),
    ("iVAE", "VAE"), ("iVAE", "PCA"), ("VAE_rot", "VAE"), ("PCA_rot", "PCA"),
    ("VAE", "X"), ("PCA", "X"), ("iVAE_rot", "H"), ("variance", "nodes")
]


def plan(source):
    archive = source == "archive"
    cases = design.tasks("main", "core") if archive else fresh_plan()
    graphs = dict(X=1, H=1, external=1, iVAE=3, vote=1, nodes=3, half=3)
    stability = ["iVAE", "nodes", "half"]
    rotated = ["external", "iVAE"]
    if archive:
        graphs.update(VAE=3, PCA=1)
        stability.append("VAE")
        rotated.extend(["VAE", "PCA"])
    else:
        graphs.update(variance=3)
        stability.append("variance")
    g = {(name, 0, m) for name, count in graphs.items() for m in range(count)}
    g |= {(name + "_rot", r, m) for name in rotated for r in range(1, 6)
          for m in range(graphs[name])}
    s = {(name, 0, 0) for name in stability}
    s |= {(name + "_rot", r, 0) for name in rotated if name in stability for r in range(1, 6)}
    return cases, {"graphs": g, "stability": s, "checks": {("", r, 0) for r in range(1, 6)}}


def validate(rows, source, table):
    cases, expected = plan(source)
    seen = defaultdict(set)
    for r in rows:
        t, n = int(r["task"]), int(r["n"])
        if t < 0 or t >= len(cases) or r["source"] != source or n not in (300, 1200):
            raise ValueError(f"Bad task {t}")
        if any(str(cases[t][k]) != r[k] for k in ("family", "world", "draw", "d")):
            raise ValueError("Wrong task labels")
        key = (r.get("method", ""), int(r["rep"]), int(r.get("member", 0)))
        if key in seen[t, n]:
            raise ValueError(f"Duplicate row {t} {n} {key}")
        seen[t, n].add(key)
        if table == "graphs":
            tp, fp, fn = (int(r[k]) for k in ("tp", "fp", "fn"))
            if (tp + fn != int(r["d"]) or min(tp, fp, fn) < 0 or
                    fp + fn != int(r["shd"]) or
                    abs(float(r["f1"]) - 2*tp / (2*tp + fp + fn)) > 1e-10):
                raise ValueError("Inconsistent edge metrics")
    if len(seen) != 2 * len(cases) or any(v != expected[table] for v in seen.values()):
        raise ValueError(f"Incomplete {source} {table}")


def aggregate(folder, source):
    grouped = defaultdict(lambda: defaultdict(list))
    audit = {}
    for table, measures in [("graphs", GRAPH), ("stability", STABILITY), ("checks", ())]:
        rows = read_csv(folder / source / (table + ".csv"))
        validate(rows, source, table)
        audit[table] = len(rows)
        if table == "checks":
            for k in ("moment_error", "max_r2_error"):
                v = np.array([float(r[k]) for r in rows])
                if not np.all(np.isfinite(v)) or v.max() > 1e-8:
                    raise ValueError(k)
                audit[k] = float(v.max())
            continue
        for r in rows:
            key = (r["family"], int(r["d"]), int(r["world"]), int(r["n"]), r["method"])
            for name in measures:
                if r[name] != "":
                    grouped[key][name].append(float(r[name]))
    worlds = []
    for (f, d, w, n, method), vals in sorted(grouped.items()):
        averages = {k: (float(np.mean(vals[k])) if vals[k] else "") for k in GRAPH + STABILITY}
        if not all(np.isfinite(v) for v in averages.values() if v != ""):
            raise ArithmeticError("Nonfinite statistic")
        worlds.append(dict(source=source, family=f, d=d, world=w, n=n, method=method, **averages))
    return worlds, audit


def bootstrap(keys):
    """Same draws for every contrast at both n values. Worlds are equally weighted."""
    strata = sorted({key[:2] for key in keys})
    rng = np.random.default_rng(SEED)
    parts = []
    for stratum in strata:
        idx = [j for j, key in enumerate(keys) if key[:2] == stratum]
        parts.append(rng.choice(idx, size=(B, len(idx)), replace=True))
    return np.column_stack(parts)


def summarize(rows, n):
    selected = [r for r in rows if r["n"] == n]
    keys = sorted({(r["family"], r["d"], r["world"]) for r in selected})
    ix = bootstrap(keys)
    lookup = {(r["family"], r["d"], r["world"], r["method"]): r for r in selected}
    stats, strata = [], []
    names = sorted({r["method"] for r in selected})
    for left, right in [(m, "") for m in names] + CONTRASTS:
        if left not in names or (right and right not in names):
            continue
        for metric in GRAPH + STABILITY:
            if right and metric in ("mse", "r2"):
                continue
            if any(lookup[(*keys[0], k)][metric] == "" for k in (left, right) if k):
                continue
            v = np.array([lookup[(*k, left)][metric] for k in keys])
            if right:
                v -= np.array([lookup[(*k, right)][metric] for k in keys])
            lo, hi = np.quantile(v[ix].mean(1), [.025, .975])
            meta = dict(source=selected[0]["source"], n=n, method=left, reference=right, metric=metric)
            stats.append(dict(**meta, worlds=len(v), mean=float(v.mean()), low=lo, high=hi,
                              positive=int((v > 1e-12).sum()), negative=int((v < -1e-12).sum())))
            for f, d in sorted({k[:2] for k in keys}):
                sub = v[[k[:2] == (f, d) for k in keys]]
                strata.append(dict(**meta, family=f, d=d, worlds=len(sub), mean=float(sub.mean())))
    return stats, strata


def check_published(strata):
    target = read_csv(HISTORY / "contrastes" / "core_paired_contrasts.csv")
    published = {(r["family"], int(r["d"]), int(r["n"]), r["representation"]): float(r["mean"])
                 for r in target if r["contrast"] == "fisher_native_minus_X_only" and r["metric"] == "f1"}
    computed = {(r["family"], r["d"], r["n"], r["method"]): r["mean"]
                for r in strata if r["metric"] == "f1" and r["reference"] == "X"
                and r["method"] in ("iVAE", "VAE", "H", "PCA")}
    if len(published) != 32 or computed.keys() != published.keys():
        raise ValueError("Wrong keys for historical contrasts")
    delta = max(abs(computed[k] - published[k]) for k in published)
    if delta > 1e-8:
        raise ArithmeticError(f"Historical means differ by {delta}")
    return delta


def replay_stats(folder):
    rows = read_csv(folder / "replay.csv")
    result = []
    for name in ("linear", "grassmann", "average"):
        sub = [r for r in rows if r["path"] == name]
        groups = sorted({r["task"] for r in sub})
        if len(sub) != 32 or len(groups) != 12:
            raise ValueError("Incomplete pilot")
        totals = {k: sum(int(r[k]) for r in sub) for k in (
            "queries", "query_changes", "query_reproduced", "query_extra", "query_vs_linear",
            "target", "reproduced", "extra", "fixes", "wrong", "edges_vs_linear")}
        means = {}
        for k in ("fraction", "permuted_fraction", "f1", "gain"):
            means[k] = np.mean([np.mean([float(r[k]) for r in sub if r["task"] == t and r[k]])
                                for t in groups])
        different = sum(int(r["edges_vs_linear"]) > 0 for r in sub)
        result.append(dict(path=name, pairs_different=different, **totals, **means))
    save_csv(folder / "replay_summary.csv", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--sources", nargs="+", choices=("fresh", "archive"), default=["archive", "fresh"])
    args = parser.parse_args()
    for source in args.sources:
        worlds, audit = aggregate(args.folder, source)
        out = args.folder / source
        save_csv(out / "worlds.csv", worlds)
        summaries, strata = [], []
        for n in (300, 1200):
            s, g = summarize(worlds, n)
            summaries.extend(s)
            strata.extend(g)
        if source == "archive":
            audit["max_error_32_historical_contrasts"] = check_published(strata)
            replay_stats(args.folder)
        save_csv(out / "summary.csv", summaries)
        save_csv(out / "strata.csv", strata)
        (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        print(source, audit)
        for r in summaries:
            if r["metric"] == "f1" and r["n"] == 300 and r["reference"] in ("", "X", "iVAE"):
                print(r["method"], r["reference"], *(f"{r[k]:.5f}" for k in ("mean", "low", "high")))


if __name__ == "__main__":
    main()
