#!/usr/bin/env python
"""Generate a small corpus of synthetic confounded datasets in different regimes.

Every dataset is written as

    <out>/<name>.csv                 observed variables (taxon_*) + metadata (age, age_group, diet, sex)
    <out>/<name>.yaml                sidecar spec: auxiliary candidates + ground-truth reference
    <out>/truth/<name>_ground_truth.npz          true hidden factors, DAG, H -> variable map
    <out>/truth/<name>_truth_adjacency.csv       true DAG among observed variables (labelled)

The regimes deliberately vary the factors we suspect drive failures: sample
size, noise, number / reach of hidden confounders, informativeness of the
auxiliary variables, nonlinearity, graph density.

Example
-------
    python scripts/make_synthetic_corpus.py --out data/synthetic_corpus
    python scripts/run_graph_grid.py --data data/synthetic_corpus --grid configs/grids/quick.yaml
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml

from cei_ivae.data import make_toy_microbiome

# name -> keyword arguments of make_toy_microbiome
REGIMES = {
    "baseline":      dict(n_samples=3000, n_hidden=3, hidden_children=5, noise_std=0.3),
    "small_n":       dict(n_samples=500, n_hidden=3, hidden_children=5, noise_std=0.3),
    "noisy":         dict(n_samples=3000, n_hidden=3, hidden_children=5, noise_std=0.8),
    "weak_aux":      dict(n_samples=3000, n_hidden=3, hidden_children=5, noise_std=0.3,
                          var_range=(0.7, 1.4), modulate_mean=False),     # u barely changes H
    "one_confounder": dict(n_samples=3000, n_hidden=1, hidden_children=6, noise_std=0.3),
    "nonlinear":     dict(n_samples=3000, n_hidden=3, hidden_children=5, noise_std=0.3, mechanism="nonlinear"),
    "dense":         dict(n_samples=3000, n_microbes=15, n_hidden=3, hidden_children=6, noise_std=0.3,
                          expected_degree=2.0),
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/synthetic_corpus")
    p.add_argument("--regimes", nargs="*", default=list(REGIMES), choices=list(REGIMES))
    p.add_argument("--seeds", nargs="*", type=int, default=[0], help="one dataset per regime and seed")
    a = p.parse_args()

    out = Path(a.out)
    (out / "truth").mkdir(parents=True, exist_ok=True)
    for regime in a.regimes:
        for seed in a.seeds:
            name = f"{regime}_s{seed}"
            toy = make_toy_microbiome(seed=seed, **REGIMES[regime])
            toy.df.to_csv(out / f"{name}.csv", index=False)
            toy.save(out / "truth", name)
            (out / "truth" / f"{name}.csv").unlink()            # keep only the truth files there
            pd.DataFrame(toy.adj_microbes, index=toy.feature_cols, columns=toy.feature_cols).to_csv(
                out / "truth" / f"{name}_truth_adjacency.csv")
            sidecar = dict(
                name=name,
                id_column="sample_id",
                aux_candidates=["age", "age_group", "diet", "sex"],
                ground_truth=f"truth/{name}_truth_adjacency.csv",
                notes=f"synthetic regime '{regime}', seed {seed}: " + ", ".join(f"{k}={v}" for k, v in REGIMES[regime].items()),
            )
            (out / f"{name}.yaml").write_text(yaml.safe_dump(sidecar, sort_keys=False))
            print(f"wrote {name}: {len(toy.df)} samples, {len(toy.feature_cols)} variables, "
                  f"{int(toy.adj_microbes.sum())} true edges, {toy.hidden.shape[1]} hidden")


if __name__ == "__main__":
    main()
