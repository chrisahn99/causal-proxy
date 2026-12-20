"""Run, resume and summarize the matched RQ3 campaign."""

import argparse
import csv
import gzip
import json
import shutil
import tempfile
import time
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from design import DESIGN, fit, tasks
from skeleton import ALPHA, DEPTH, PRIMARY, ci_test, compare, pc, views


def metrics(edges, truth):
    tp, fp, fn = len(edges & truth), len(edges - truth), len(truth - edges)
    return dict(tp=tp, fp=fp, fn=fn, shd=fp + fn, edges=len(edges),
                precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
                f1=2 * tp / max(1, 2 * tp + fp + fn))


def r2_probe(z, h, z_cal, h_cal):
    coefficients = np.linalg.lstsq(
        np.column_stack((np.ones(len(z_cal)), z_cal)), h_cal, rcond=None)[0]
    errors = h - np.column_stack((np.ones(len(z)), z)) @ coefficients
    r2 = 1 - (errors ** 2).sum(0) / ((h - h.mean(0)) ** 2).sum(0)
    return dict(r2=float(r2.mean()), **{f"r2_H{i+1}": float(r) for i, r in enumerate(r2)})


def emit(handle, row):
    handle.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def evaluate(case, archive, part, trace_file):
    truth = set(zip(*np.nonzero(archive["B"])))
    truth = {(int(i), int(j)) for i, j in truth}
    sizes = (len(archive["X"]),) if case["stage"] == "smoke" else (300,)
    if part == "core" and case["stage"] in ("main", "confirm"):
        sizes += (1200,)
    rows = []
    for n in sizes:
        x, h = archive["X"][:n], archive["H"][:n]
        reps = [("X_only", 0, np.empty((n, 0)), None), ("H", 0, h, archive["H_cal"])]
        for name in ("PCA", "VAE", "iVAE"):
            for index in range(1 if part == "kci" else len(archive[name])):
                reps.append((name, index, archive[name][index, :n], archive[f"{name}_cal"][index]))
        for representation, replicate, z, z_cal in reps:
            variants = {"native": z} if z_cal is None else views(z, z_cal)
            probe = {} if z_cal is None else r2_probe(z, h, z_cal, archive["H_cal"])
            methods = ("fisher", "rankZ") if part == "core" else ("fisher", "rankZ", "kci")
            for method in methods:
                # X-only Fisher and rankZ are identical by construction.
                active = variants
                if method == "kci":
                    active = {key: value for key, value in variants.items()
                              if key in ("native", "rotation", "monotone_0.5", PRIMARY)}
                for transform, value in active.items():
                    start = time.perf_counter()
                    labels = dict(n=n, representation=representation, replicate=replicate,
                                  method=method, transform=transform)
                    test = ci_test(x, value, method)
                    edges, trace = pc(test, case["d"])
                    for (i, j, s), details in trace.items():
                        level, p, r, rank, condition, removed = details
                        emit(trace_file, dict(labels, record="search", pair=[i, j], S=s, level=level,
                                              p=p, r=r, rank=rank, condition=condition, removed=removed))
                    if transform == "native":
                        native_test, native_edges, native_trace = test, edges, trace
                    changed = edges ^ native_edges
                    flips, first = 0, None
                    validate = (method == "fisher" and transform in ("rotation", "inverse")
                                or method == "rankZ" and transform.startswith("monotone"))
                    if transform != "native":
                        for item in compare(native_test, test, native_trace, trace):
                            if validate and abs(item["p_native"] - item["p_transform"]) > 1e-8:
                                raise AssertionError(f"Failed invariance control: {labels}, {item}")
                            if item["flip"]:
                                flips += 1
                                if first is None:
                                    first = [item["pair"], item["S"]]
                            emit(trace_file, dict(labels, record="fixed_conditioning_replay", **item))
                    if validate and (changed or flips):
                        raise AssertionError(f"Failed invariance control: {labels}")
                    emit(trace_file, dict(labels, record="skeleton", edges=sorted(edges)))
                    coverage = len(native_trace.keys() | trace.keys())
                    rows.append(dict(case, part=part, **labels, **probe, **metrics(edges, truth),
                                     jaccard=len(changed) / max(1, len(edges | native_edges)),
                                     both_empty=int(not (edges | native_edges)), changed=len(changed),
                                     true_lost=len((native_edges - edges) & truth),
                                     true_added=len((edges - native_edges) & truth),
                                     false_removed=len((native_edges - edges) - truth),
                                     false_added=len((edges - native_edges) - truth),
                                     queries=len(trace), replay_queries=coverage, flips=flips,
                                     first_flip=first, seconds=time.perf_counter() - start))
    return rows


def task_output(root, stage, part, index):
    return root / stage / part / f"{index:04d}"


def execute(args):
    case = tasks(args.stage, args.part)[args.task]
    dest = task_output(args.out, args.stage, args.part, args.task)
    if (dest / "result.json").is_file():
        print(f"Already complete: {dest}", flush=True)
        return
    cache = args.out / args.stage / "latents" / f'{case["task"]:04d}.npz'
    if args.part == "core":
        fit(case, cache)
    elif not cache.is_file():
        raise FileNotFoundError(f"Complete the matching core task first: {cache}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{dest.name}-", dir=dest.parent))
    try:
        with np.load(cache) as archive, gzip.open(temporary / "ci.jsonl.gz", "wt", encoding="utf-8") as trace:
            rows = evaluate(case, archive, args.part, trace)
            record = dict(case=case, alpha=ALPHA, depth=DEPTH, numpy=version("numpy"),
                          scipy=version("scipy"), torch=version("torch"),
                          causal_learn=version("causal-learn") if args.part == "kci" else None,
                          fit_seconds=float(archive["fit_seconds"]), rows=rows)
        with (temporary / "result.json").open("w", encoding="utf-8") as handle:
            emit(handle, record)
        try:
            temporary.rename(dest)
        except OSError:
            if not (dest / "result.json").is_file():
                raise
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    print(f"Published {dest} ({len(rows)} skeletons)", flush=True)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
            writer.writeheader()
            writer.writerows(rows)


def summarize(args):
    from summary import aggregate

    plan = tasks(args.stage, args.part)
    folders = [task_output(args.out, args.stage, args.part, index) for index in range(len(plan))]
    missing = [index for index, folder in enumerate(folders) if not (folder / "result.json").is_file()]
    print(f"{len(plan) - len(missing)}/{len(plan)} published. Missing: {','.join(map(str, missing))}")
    if args.command == "status" or (missing and not args.allow_partial):
        return int(bool(missing))
    rows = []
    for index, folder in enumerate(folders):
        if index not in missing:
            rows.extend(json.loads((folder / "result.json").read_text(encoding="utf-8"))["rows"])
    folder = args.out / args.stage / args.part
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "metrics.csv", rows)
    averages, contrasts = aggregate(rows)
    write_csv(folder / "world_summary.csv", averages)
    write_csv(folder / "paired_contrasts.csv", contrasts)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("count", "plan", "run", "status", "summarize", "preflight"))
    parser.add_argument("--stage", choices=DESIGN, default="pilot")
    parser.add_argument("--part", choices=("core", "kci"), default="core")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    plan = tasks(args.stage, args.part)
    if args.command == "count":
        print(len(plan))
    elif args.command == "plan":
        for index, case in enumerate(plan):
            print(index, json.dumps(case))
    elif args.command == "run":
        if not 0 <= args.task < len(plan):
            parser.error(f"task must be in [0, {len(plan) - 1}]")
        execute(args)
    elif args.command == "preflight":
        import torch
        import yaml

        rng = np.random.default_rng(42)
        data = rng.normal(size=(80, 5))
        data[:, 1] += data[:, 0]
        x, z = data[:, :2], data[:, 2:]
        expected = np.corrcoef(x.T)[0, 1]
        p, actual, _, _ = ci_test(x, z[:, :0], "fisher")(0, 1, ())
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
        if p >= ALPHA:
            raise AssertionError("Fisher failed to detect a strong known association")
        controls = np.column_stack((np.ones(len(z)), z))
        residuals = x - controls @ np.linalg.lstsq(controls, x, rcond=None)[0]
        _, actual, rank, _ = ci_test(x, z, "fisher")(0, 1, ())
        np.testing.assert_allclose(actual, np.corrcoef(residuals.T)[0, 1], atol=1e-12, rtol=0)
        if rank != z.shape[1]:
            raise AssertionError("Fisher omitted conditioning dimensions")
        print(f"NumPy {version('numpy')}, SciPy {version('scipy')}, PyTorch {torch.__version__}, "
              f"PyYAML {yaml.__version__}")
        if args.part == "kci":
            p = ci_test(x, z, "kci")(0, 1, ())[0]
            print(f"causal-learn {version('causal-learn')}, KCI p={p:.5f}")
    else:
        return summarize(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
