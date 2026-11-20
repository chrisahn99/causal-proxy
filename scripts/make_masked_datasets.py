"""Experiment 2: hide a common cause in the external benchmarks.

For each dataset in data/external/, every node with at least two children is a
candidate confounder. Each selected candidate is hidden in turn: its column is
removed from the data, and its values are kept aside in hidden.csv.

Reference graph = latent projection of the true DAG on the remaining nodes:
- edges between remaining nodes are kept;
- if the hidden node has parents, each parent -> child (of the hidden node) is
  added, because that indirect effect becomes direct once the node is hidden.
Pairs of children of the hidden node that are not adjacent in the reference are
"confounded pairs": PC on the observed variables alone tends to link them, and
a good representation of the hidden node should remove those spurious edges.

Output per masked dataset, in data/masked/<dataset>__hide_<node>/:
  data.csv, truth_adjacency.csv, hidden.csv, confounding.json
plus the manifest configs/datasets/masked_xavier.yaml.

Usage:
  python scripts/make_masked_datasets.py
  python scripts/make_masked_datasets.py --roots-only --max-per-dataset 3
"""
import argparse
import itertools
import json
import os
import re
from pathlib import Path

import pandas as pd
import yaml


def latent_projection(adj, hidden):
    keep = [c for c in adj.columns if c != hidden]
    proj = adj.loc[keep, keep].copy()
    parents = [p for p in keep if adj.loc[p, hidden]]
    children = [c for c in keep if adj.loc[hidden, c]]
    for parent in parents:
        for child in children:
            proj.loc[parent, child] = 1
    return proj, parents, children


def confounded_pairs(proj, children):
    pairs = []
    for a, b in itertools.combinations(children, 2):
        if not proj.loc[a, b] and not proj.loc[b, a]:
            pairs.append([a, b])
    return pairs


def safe_name(name):
    return re.sub(r"[^A-Za-z0-9_]", "", str(name)) or "node"


def relative(path, start):
    return os.path.relpath(path, start).replace("\\", "/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/external")
    parser.add_argument("--out", default="data/masked")
    parser.add_argument("--manifest", default="configs/datasets/masked_xavier.yaml")
    parser.add_argument("--min-children", type=int, default=2)
    parser.add_argument("--max-per-dataset", type=int, default=2,
                        help="hide at most this many different nodes per dataset (one at a time)")
    parser.add_argument("--roots-only", action="store_true",
                        help="only hide nodes without parents (pure confounders)")
    args = parser.parse_args()

    source, out, manifest = Path(args.source), Path(args.out), Path(args.manifest)
    entries = []

    for folder in sorted(p for p in source.iterdir() if p.is_dir()):
        data_path, truth_path = folder / "data.csv", folder / "truth_adjacency.csv"
        if not (data_path.exists() and truth_path.exists()):
            continue
        data = pd.read_csv(data_path)
        truth = pd.read_csv(truth_path, index_col=0)
        truth.index = truth.index.astype(str)
        truth.columns = truth.columns.astype(str)
        data.columns = data.columns.astype(str)

        candidates = []
        for node in truth.columns:
            n_children = int(truth.loc[node].sum())
            n_parents = int(truth[node].sum())
            if n_children < args.min_children or (args.roots_only and n_parents > 0):
                continue
            proj, parents, children = latent_projection(truth, node)
            pairs = confounded_pairs(proj, children)
            if pairs:
                candidates.append((len(pairs), n_children, node, proj, parents, children, pairs))

        # Most confounding first: more spurious pairs, then more children
        candidates.sort(key=lambda c: (-c[0], -c[1], c[2]))
        for _, _, node, proj, parents, children, pairs in candidates[: args.max_per_dataset]:
            name = f"{folder.name}__hide_{safe_name(node)}"
            target = out / name
            target.mkdir(parents=True, exist_ok=True)
            data.drop(columns=[node]).to_csv(target / "data.csv", index=False)
            data[[node]].rename(columns={node: "H1"}).to_csv(target / "hidden.csv", index=False)
            proj.astype(int).to_csv(target / "truth_adjacency.csv")
            info = {
                "experiment": "masked",
                "source_dataset": folder.name,
                "hidden": [node],
                "hidden_is_root": len(parents) == 0,
                "hidden_parents": parents,
                "hidden_children": children,
                "confounded_pairs": pairs,
            }
            (target / "confounding.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
            entries.append({
                "name": name,
                "path": relative(target / "data.csv", manifest.parent),
                "observed": [c for c in data.columns if c != node],
                "aux_candidates": [],
                "preprocessing": [{"name": "standardize"}],
                "ground_truth": relative(target / "truth_adjacency.csv", manifest.parent),
                "notes": f"masked: {node} hidden from {folder.name}",
            })
            print(f"{name}: hidden={node} children={len(children)} "
                  f"parents={len(parents)} confounded pairs={len(pairs)}")

    manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest, "w", encoding="utf-8") as handle:
        yaml.safe_dump({"datasets": entries}, handle, sort_keys=False, allow_unicode=False)
    print(f"wrote {manifest} with {len(entries)} datasets")


if __name__ == "__main__":
    main()
