#!/usr/bin/env python
"""Experiment D: derived multi-environment datasets on benchmark DAGs (DERIVED DATA, not the benchmark itself).

For every graph of a benchmark with at least one eligible root (no parent, >= 2 children), the same root
choice as experiment C (``root_mask_sets(A, 1, 1, seed + graph_id)``) is hidden and new data are drawn from an
SCM on the published DAG, where the hidden root's noise changes across ``n_envs`` environments
(:mod:`cei_ivae.benchmarks.derived`). One folder per modulation type::

    <out>/<ID>_D/<modulation>/<name>.csv + .yaml + truth/<name>_truth.npz + meta/index.csv

The sidecars offer ``env`` (true u), ``env_coarse`` (partly informative) and ``batch`` (irrelevant) as u
candidates. The truth stores the true environment, so the u-z signals of the evaluation work.

Example
-------
    python scripts/make_derived_benchmarks.py --ids G01 --modulation variance mean --max-graphs 8
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from cei_ivae.benchmarks import SOURCES, iter_benchmark, root_mask_sets, write_dataset
from cei_ivae.benchmarks.derived import MODULATIONS, DeriveConfig, derive_multienv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", nargs="+", default=["G01"], choices=sorted(SOURCES))
    ap.add_argument("--raw", default="data/raw/benchmarks")
    ap.add_argument("--out", default="data/derived/benchmarks")
    ap.add_argument("--modulation", nargs="+", default=["variance", "mean"], choices=MODULATIONS)
    ap.add_argument("--n-samples", type=int, default=2000)
    ap.add_argument("--n-envs", type=int, default=10)
    ap.add_argument("--env-strength", default="strong")
    ap.add_argument("--mechanism", default="linear")
    ap.add_argument("--mask-k", type=int, default=1)
    ap.add_argument("--max-graphs", type=int, default=None, help="first N eligible graphs only (pilot)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    for bid in a.ids:
        n_graphs = 0
        rows = []
        for bg in iter_benchmark(bid, a.raw):
            if bg.reference_type == "cyclic":
                raise SystemExit(f"{bid}: derived data need a DAG")
            sets = root_mask_sets(bg.A, a.mask_k, 1, a.seed + bg.graph_id)
            if not sets:
                continue
            if a.max_graphs is not None and n_graphs >= a.max_graphs:
                break
            n_graphs += 1
            hidden = list(sets[0])
            for mod in a.modulation:
                cfg = DeriveConfig(n_samples=a.n_samples, n_envs=a.n_envs, modulation=mod,
                                   env_strength=a.env_strength, mechanism=a.mechanism)
                dg = derive_multienv(bg, hidden, cfg, seed=a.seed + 1000 * bg.graph_id)
                folder = Path(a.out) / f"{bid}_D" / mod
                csv = write_dataset(dg, folder, hidden, source_info=dict(derived=True, **dg.info),
                                    aux_candidates=["env", "env_coarse", "batch"], name_suffix=f"__D{mod}")
                rows.append(dict(name=csv.stem, folder=str(folder), bench_id=bid, graph_id=bg.graph_id,
                                 modulation=mod, hidden=json.dumps([bg.names[h] for h in hidden]),
                                 mechanism=a.mechanism, n_envs=a.n_envs, env_strength=a.env_strength))
        idx = pd.DataFrame(rows)
        for folder, part in idx.groupby("folder"):
            (Path(folder) / "meta").mkdir(exist_ok=True)
            part.drop(columns="folder").to_csv(Path(folder) / "meta" / "index.csv", index=False)
        print(f"{bid}: {n_graphs} graphs x {len(a.modulation)} modulations = {len(idx)} derived datasets "
              f"-> {Path(a.out) / (bid + '_D')}")


if __name__ == "__main__":
    main()
