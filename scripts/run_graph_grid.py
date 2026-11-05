#!/usr/bin/env python
"""Populate a causal-graph corpus: datasets x grid of configurations.

Each configuration = iVAE (u chosen by a strategy, latent dimension chosen by a
strategy, hyper-parameter preset) -> PC on [observed variables, latents].
One folder per graph under <out>/graphs/<dataset_id>/<run_id>/, one row per
graph in <out>/ledger.csv. Re-running the same command only computes what is
missing.

Inputs (--data, one or more):
    a table file (.csv/.tsv/.parquet), optionally with a sidecar <name>.yaml
    a directory of table files
    a manifest .yaml with a top-level `datasets:` list

Examples
--------
    # one CSV, roles auto-detected, quick grid
    python scripts/run_graph_grid.py --data my_data.csv --grid configs/grids/quick.yaml

    # restrict / impose the auxiliary candidates
    python scripts/run_graph_grid.py --data my_data.csv --aux-candidates age diet sex

    # a whole folder of datasets, standard grid, results in a shared corpus
    python scripts/run_graph_grid.py --data data/corpus/ --grid configs/grids/standard.yaml --out results/graph_corpus

    # see what would run, without running
    python scripts/run_graph_grid.py --data data/corpus/ --grid configs/grids/standard.yaml --dry-run

    # 4 parallel jobs (e.g. on a cluster): shard i of 4
    python scripts/run_graph_grid.py --data data/corpus/ --shard 0/4 &  ... --shard 3/4
"""

import argparse
import sys

from cei_ivae.failure_modes import GridSpec, collect_specs, run_grid


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", nargs="+", required=True, help="table file(s), directories or manifest YAML(s)")
    p.add_argument("--grid", default="configs/grids/quick.yaml", help="grid YAML")
    p.add_argument("--out", default="results/graph_corpus", help="corpus directory")
    p.add_argument("--aux-candidates", nargs="*", default=None,
                   help="columns allowed as u (overrides auto-detection for every dataset)")
    p.add_argument("--observed", nargs="*", default=None, help="explicit observed variables (graph nodes)")
    p.add_argument("--observed-prefix", default=None, help="observed variables = columns with this prefix")
    p.add_argument("--id-column", default=None)
    p.add_argument("--preprocessing", default=None, choices=["standardize", "clr", "none"],
                   help="shortcut: standardize (default) | clr (= prevalence filter + clr + standardize) | none")
    p.add_argument("--max-observed", type=int, default=None, help="keep the N highest-variance observed variables")
    p.add_argument("--dry-run", action="store_true", help="print the plan only")
    p.add_argument("--force", action="store_true", help="recompute existing runs")
    p.add_argument("--max-runs", type=int, default=None, help="stop after N new runs")
    p.add_argument("--shard", default="0/1", help="i/n: only run shard i of n")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()

    overrides = {}
    if a.aux_candidates is not None:
        overrides["aux_candidates"] = a.aux_candidates
    if a.observed:
        overrides["observed"] = a.observed
    if a.observed_prefix:
        overrides["observed_prefix"] = a.observed_prefix
    if a.id_column:
        overrides["id_column"] = a.id_column
    if a.max_observed:
        overrides["max_observed"] = a.max_observed
    if a.preprocessing:
        overrides["preprocessing"] = {
            "standardize": [{"name": "standardize"}],
            "clr": [{"name": "filter_prevalence", "min_prevalence": 0.1}, {"name": "clr", "pseudocount": 0.5},
                    {"name": "standardize"}],
            "none": [],
        }[a.preprocessing]

    specs = collect_specs(a.data, overrides)
    grid = GridSpec.from_yaml(a.grid)
    i, n = map(int, a.shard.split("/"))
    print(f"grid '{grid.name}' ({grid.design}) on {len(specs)} dataset(s) -> {a.out}")
    res = run_grid(specs, grid, a.out, force=a.force, dry_run=a.dry_run, max_runs=a.max_runs,
                   shard=(i, n), verbose=not a.quiet)
    if len(res):
        print("\nsummary:")
        print(res.groupby(["dataset_id", "status"]).size().to_string())
        if a.dry_run:
            print("\nconfigurations per axis value (first dataset):")
            first = res[res.dataset_id == res.dataset_id.iloc[0]]
            for col in ["aux", "latent_dim", "ivae", "alpha", "seed"]:
                print(f"  {col:11s}", {k: int(v) for k, v in first[col].value_counts(sort=False).items()})
    return 0 if "failed" not in set(res.get("status", [])) else 1


if __name__ == "__main__":
    sys.exit(main())
