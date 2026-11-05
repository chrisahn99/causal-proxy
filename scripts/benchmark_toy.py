#!/usr/bin/env python
"""Benchmark the pipeline on many random toy datasets (known ground truth).

For each seed: simulate a confounded dataset, train the iVAE, then compare
causal discovery on the microbe graph for

* ``observed``  -- PC on X only (naive),
* ``augmented`` -- PC on [X, Ẑ] (iVAE latents),
* ``oracle``    -- PC on [X, H] (true hidden factors: the best we could hope for).

Prints mean skeleton F1 / SHD / #spurious / #missed edges and writes a CSV.
This is the place to measure any methodological improvement.

Example
-------
    python scripts/benchmark_toy.py --seeds 0 1 2 3 4 --n-samples 5000
"""

import argparse
import warnings

import pandas as pd

from cei_ivae.causal import CausalConfig, discover
from cei_ivae.data import DataConfig, make_toy_microbiome, prepare_data
from cei_ivae.metrics import graph_metrics, mean_corr_coef
from cei_ivae.models import IVAEConfig
from cei_ivae.training import TrainConfig, encode_latents, train_ivae

warnings.filterwarnings("ignore")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--n-samples", type=int, default=5000)
    p.add_argument("--n-microbes", type=int, default=10)
    p.add_argument("--n-hidden", type=int, default=3)
    p.add_argument("--hidden-children", type=int, default=5)
    p.add_argument("--noise-std", type=float, default=0.3)
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--out", default="outputs/benchmark_toy.csv")
    a = p.parse_args()

    rows = []
    for seed in a.seeds:
        toy = make_toy_microbiome(n_samples=a.n_samples, n_microbes=a.n_microbes, n_hidden=a.n_hidden,
                                  hidden_children=a.hidden_children, noise_std=a.noise_std, seed=seed)
        data = prepare_data(DataConfig(feature_prefix="taxon_", aux=["age_group", "diet"], aux_combine=True),
                            df=toy.df)
        tr = train_ivae(data.X, data.U, IVAEConfig(latent_dim=a.n_hidden),
                        TrainConfig(epochs=a.epochs, lr=3e-3, early_stopping_patience=30, log_every=0, seed=seed))
        Z = encode_latents(tr.model, data.X, data.U)
        mcc = mean_corr_coef(toy.hidden, Z)
        cc = CausalConfig(alpha=a.alpha)
        for name, mode, latents in [("observed", "observed", None), ("augmented", "augmented", Z),
                                    ("oracle", "augmented", toy.hidden)]:
            res = discover(data.X, data.feature_names, latents, mode=mode, config=cc)
            m = graph_metrics(toy.adj_microbes, res.feature_graph.adj)
            rows.append(dict(seed=seed, method=name, mcc=mcc, skeleton_f1=m["skeleton_f1"],
                             precision=m["skeleton_precision"], recall=m["skeleton_recall"], shd=m["shd"],
                             spurious=len(m["extra_edges"]), missed=len(m["missing_edges"])))
        print(f"seed {seed}: MCC {mcc:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(df.groupby("method", sort=False).mean(numeric_only=True).drop(columns="seed").round(3))
    print(f"\nsaved to {a.out}")


if __name__ == "__main__":
    main()
