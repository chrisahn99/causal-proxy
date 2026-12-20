"""Evaluate the frozen plan without retraining or selecting any models."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from pc import distance, gram, probe, r2, rotate, score, skeleton, vote
from study import design, fresh_plan, historical, save_csv
from train import INPUTS, digest, seed

REPS = 5


def check_case(case, a, fresh):
    b, loadings = design.graph(case)
    np.testing.assert_allclose(a["B"], b, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(a["L"], loadings, atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(a["iVAE_seed"], [seed(case, r) for r in range(3)])
    if a["X"].shape != (1200, case["d"]) or a["iVAE"].shape != (3, 1200, 3):
        raise ValueError(f"Unexpected shapes {case}")
    if fresh:
        tag = json.loads(str(a["signature"]))
        # A Windows checkout may use CRLF for the historical Python modules.
        lf = [hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in INPUTS]
        if (tag["case"] != case or tag["mini"] or
                tag["files"] not in ([digest(p) for p in INPUTS], lf)):
            raise ValueError("Cache does not match the full protocol and code")
        if not (np.isfinite(a["var"]).all() and (a["var"] > 0).all()):
            raise ValueError("Bad variances")
    return {(int(i), int(j)) for i, j in zip(*np.nonzero(b))}


def one_size(case, a, source, n, truth):
    t, d = case["task"], case["d"]
    x, h, hc = a["X"][:n], a["H"][:n], a["H_cal"]
    meta = dict(source=source, family=case["family"], d=d, world=case["world"],
                draw=case["draw"], task=t, n=n)
    rows, stability, checks = [], [], []
    coords = [20261219, int(source == "fresh"), t, n]

    def record(method, edges, rep=0, member=0, recover="", mse="", fit_seed="", epoch=""):
        rows.append(dict(**meta, method=method, rep=rep, member=member,
                         **score(edges, truth), r2=recover, mse=mse, seed=fit_seed, epoch=epoch))

    def agreement(method, graphs, rep=0):
        pairs = list(combinations(graphs, 2))
        j = np.mean([distance(g, e) for g, e in pairs])
        shared_fp = len(set.intersection(*graphs) - truth)
        shared_fn = len(truth - set.union(*graphs))
        stability.append(dict(**meta, method=method, rep=rep, jaccard_distance=j,
                              shared_fp=shared_fp, shared_fn=shared_fn))

    record("X", skeleton(gram(x), n, 0))
    record("H", skeleton(gram(x, h), n))
    blocks, labels, coefs = [], [], []
    methods = ["iVAE", "VAE", "PCA"] if source == "archive" else ["iVAE"]
    for name in methods:
        z = np.asarray(a[name][:, :n], dtype=float)
        cal = np.asarray(a[name + "_cal"], dtype=float)
        for k, view in enumerate(z):
            blocks.append(view)
            labels.append((name, k))
            coefs.append(probe(cal[k], hc))
    # Independent errors in an external noisy measurement of H. No function of X.
    rng = np.random.default_rng(coords + [0])
    blocks.append(h + rng.normal(size=h.shape))
    labels.append(("external", 0))
    coefs.append(probe(hc + rng.normal(size=hc.shape), hc))
    base = np.column_stack(blocks)
    initial = [r2(z, h, w) for z, w in zip(blocks, coefs)]
    alt = {"nodes": [], "half": [], "variance": []}
    for rep in range(REPS + 1):
        zall, err = (rotate(h, base, np.random.default_rng(coords + [rep]))
                     if rep else (base, 0.))
        graphs = {}
        drift = 0.
        for j, (name, k) in enumerate(labels):
            z = zall[:, 3*j:3*j+3]
            recovery = r2(z, h, coefs[j])
            drift = max(drift, float(np.max(np.abs(recovery - initial[j]))))
            if not np.isfinite(recovery).all() or drift > 1e-8:
                raise ArithmeticError(f"R² drift: {drift}")
            method = name + ("_rot" if rep else "")
            g = skeleton(gram(x, z), n)
            graphs.setdefault(method, []).append(g)
            mse, epoch, fit_seed = "", "", ""
            if not rep and name == "iVAE":
                if source == "fresh":
                    mse = float(a["mse"][k, :n].mean(dtype=float))
                    epoch = a["epoch"][k]
                    alt["variance"].append(skeleton(gram(x, z, a["var"][k, :n]), n))
                else:
                    epoch = a["iVAE_epoch"][k]
                fit_seed = a["iVAE_seed"][k]
                augmented = skeleton(gram(np.column_stack((x, z))), n, 0)
                alt["nodes"].append({(i, m) for i, m in augmented if m < d})
                alt["half"].append(skeleton(gram(x, z, weight=.5), n))
            record(method, g, rep, k, float(recovery.mean()), mse, fit_seed, epoch)
        for name, group in graphs.items():
            if len(group) == 3:
                agreement(name, group, rep)
                if name == "iVAE":
                    record("vote", vote(group))
        if rep:
            checks.append(dict(**meta, rep=rep, moment_error=err, max_r2_error=drift))
    for method, group in alt.items():
        if group:
            agreement(method, group)
            for k, g in enumerate(group):
                record(method, g, member=k)
    return rows, stability, checks


def evaluate(job):
    source, case, path = job
    with np.load(path, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files if not k.endswith(("_train", "_val"))}
    truth = check_case(case, arrays, source == "fresh")
    result = [[], [], []]
    for n in (300, 1200):
        for buf, part in zip(result, one_size(case, arrays, source, n, truth)):
            buf.extend(part)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("fresh", "archive"))
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--quick", action="store_true", help="One task in each stratum")
    args = parser.parse_args()
    if args.source == "archive":
        cases = design.tasks("main", "core")[::60 if args.quick else 1]
        paths = historical(args.inputs, [c["task"] for c in cases])
    else:
        cases = fresh_plan()[::12 if args.quick else 1]
        paths = (args.inputs / f'{c["task"]:04d}.npz' for c in cases)
    jobs = ((args.source, c, p) for c, p in zip(cases, paths))
    data = [[], [], []]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(evaluate, jobs), 1):
            for buf, part in zip(data, result):
                buf.extend(part)
            if args.quick or i % 12 == 0:
                print(f"{args.source} {i}/{len(cases)} tasks", flush=True)
    if i != len(cases):
        raise RuntimeError("Incomplete plan")
    target = args.out / ("quick" if args.quick else "") / args.source
    for name, rows in zip(("graphs", "stability", "checks"), data):
        save_csv(target / f"{name}.csv", rows)


if __name__ == "__main__":
    main()
