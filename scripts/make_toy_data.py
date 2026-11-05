#!/usr/bin/env python
"""Generate the toy confounded microbiome dataset (with ground truth).

Writes ``<out>/toy_microbiome.csv`` (what the pipeline sees) and
``<out>/toy_microbiome_ground_truth.npz`` (true H, true DAG, H -> microbe map).

Examples
--------
    python scripts/make_toy_data.py
    python scripts/make_toy_data.py --n-samples 2000 --n-hidden 2 --seed 3 --mechanism nonlinear
"""

import argparse

import numpy as np

from cei_ivae.data import make_toy_microbiome


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/toy", help="output directory")
    p.add_argument("--name", default="toy_microbiome", help="file name stem")
    p.add_argument("--n-samples", type=int, default=5000)
    p.add_argument("--n-microbes", type=int, default=10)
    p.add_argument("--n-hidden", type=int, default=3)
    p.add_argument("--hidden-children", type=int, default=5, help="microbes affected by each hidden factor")
    p.add_argument("--expected-degree", type=float, default=1.0, help="true microbe->microbe edges per node")
    p.add_argument("--noise-std", type=float, default=0.3)
    p.add_argument("--mechanism", choices=["linear", "nonlinear"], default="linear")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()

    toy = make_toy_microbiome(n_samples=a.n_samples, n_microbes=a.n_microbes, n_hidden=a.n_hidden,
                              hidden_children=a.hidden_children, expected_degree=a.expected_degree,
                              noise_std=a.noise_std, mechanism=a.mechanism, seed=a.seed)
    path = toy.save(a.out, a.name)
    print(f"wrote {path} ({len(toy.df)} samples, {len(toy.feature_cols)} taxa, {toy.hidden.shape[1]} hidden factors)")
    print("true microbe -> microbe edges:")
    for i, j in zip(*np.nonzero(toy.adj_microbes)):
        print(f"   {toy.feature_cols[i]} -> {toy.feature_cols[j]}")
    for k, row in enumerate(toy.adj_hidden):
        print(f"H{k + 1} -> {[toy.feature_cols[j] for j in np.flatnonzero(row)]}")
    print(f"{len(toy.spurious_pairs())} microbe pairs are linked ONLY through a hidden factor")


if __name__ == "__main__":
    main()
