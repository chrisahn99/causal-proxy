#!/usr/bin/env python
"""Download and convert external benchmark datasets into graph-corpus datasets.

For each benchmark ID, every (data, reference DAG) pair is written to ``<out>/<ID>/`` in the
format of :mod:`cei_ivae.synthetic` (CSV + sidecar YAML + ``truth/<name>_truth.npz``), so that the
grid runner and ``cei_ivae.synthetic.evaluate`` work unchanged:

* ``--mask-k 0`` (default): the full graph, nothing masked (experiment A: how well does PC do alone?);
* ``--mask-k 1 2``: also mask k root nodes that have >= 2 children (experiment B/C: hidden confounders
  with a known truth), up to ``--max-sets`` different choices per graph and k. They are written to
  ``<out>/<ID>/mask<k>/`` so that each folder can be run with a grid whose ``fixed:k`` matches.

Also writes ``meta/index.csv`` in each folder (one row per dataset) with checks and descriptors:
the adjacency-convention check on the data, dependence between root nodes (a common cause missing from
the reference), the number of confounded pairs created by masking, and the archive's sha256.

Example
-------
    python scripts/prepare_benchmarks.py --ids B01 G01 G04
    python scripts/prepare_benchmarks.py --ids B01 --mask-k 0 1 2 --max-sets 3
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cei_ivae.benchmarks import (SOURCES, archive_info, convention_check, dataset_name, eligible_roots, fetch,
                                 iter_benchmark, root_dependence, root_mask_sets, write_dataset)
from cei_ivae.metrics import skeleton
from cei_ivae.synthetic.graphs import latent_projection


def n_confounded_pairs(A: np.ndarray, hidden) -> int:
    hidden = sorted(hidden)
    obs = [i for i in range(len(A)) if i not in set(hidden)]
    perm = obs + hidden
    _, D, B = latent_projection(A[np.ix_(perm, perm)], np.arange(len(obs), len(A)))
    iu = np.triu_indices(len(obs), 1)
    return int(((B > 0) & (skeleton(D) == 0))[iu].sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", nargs="+", default=["B01", "G01", "G04"], choices=sorted(SOURCES))
    ap.add_argument("--raw", default="data/raw/benchmarks", help="where archives are downloaded")
    ap.add_argument("--out", default="data/processed/benchmarks")
    ap.add_argument("--mask-k", nargs="+", type=int, default=[0], help="0 = full graph; k > 0 = mask k roots")
    ap.add_argument("--max-sets", type=int, default=3, help="max root sets per graph and k")
    ap.add_argument("--min-children", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-download", action="store_true")
    a = ap.parse_args()

    for bid in a.ids:
        if not a.no_download:
            fetch(bid, a.raw)
        info = archive_info(bid, a.raw)
        root = Path(a.out) / bid
        rows = []
        for bg in iter_benchmark(bid, a.raw):
            # d-separation (used by the convention check) is not defined the same way on cyclic graphs
            conv = (convention_check(bg.A, bg.X) if bg.reference_type != "cyclic"
                    else dict(verdict="n/a (cyclic reference)"))
            if bg.reference_type == "cyclic" and max(a.mask_k) > 0:
                raise SystemExit(f"{bid}: masking is not supported on a cyclic reference")
            if conv["verdict"] == "A[i,j]: j->i":
                print(f"  WARNING {bg.tag}: the data look more consistent with the transposed graph")
            base = dict(bench_id=bid, graph_id=bg.graph_id, reference_type=bg.reference_type,
                        n_samples=len(bg.X), n_nodes=len(bg.names), n_edges=int(bg.A.sum()),
                        n_eligible_roots=len(eligible_roots(bg.A, a.min_children)),
                        convention=conv["verdict"], **root_dependence(bg.A, bg.X), sha256=info["sha256"])
            for k in a.mask_k:
                sets = [()] if k == 0 else root_mask_sets(bg.A, k, a.max_sets, a.seed + bg.graph_id, a.min_children)
                for hidden in sets:
                    folder = root if k == 0 else root / f"mask{k}"
                    write_dataset(bg, folder, hidden, source_info=info)
                    rows.append(dict(name=dataset_name(bg, hidden), folder=str(folder), **base, mask_k=k,
                                     hidden=json.dumps([bg.names[h] for h in hidden]),
                                     n_confounded_pairs=n_confounded_pairs(bg.A, hidden) if hidden else 0))
        idx = pd.DataFrame(rows)
        for folder, part in idx.groupby("folder"):   # in meta/: the grid runner reads every table in folder
            (Path(folder) / "meta").mkdir(exist_ok=True)
            part.drop(columns="folder").to_csv(Path(folder) / "meta" / "index.csv", index=False)
        conv = idx.drop_duplicates("graph_id").convention.value_counts().to_dict()
        print(f"{bid}: {len(idx)} datasets -> {root}  (convention per graph: {conv}; "
              f"graphs with dependent roots: {(idx.drop_duplicates('graph_id').n_root_pairs_dependent > 0).sum()})")
        if len(a.mask_k) > 1 or a.mask_k[0] > 0:
            print(idx.groupby("mask_k").agg(datasets=("name", "size"),
                                            mean_confounded_pairs=("n_confounded_pairs", "mean")).round(2))


if __name__ == "__main__":
    main()
