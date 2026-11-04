#!/usr/bin/env python
"""Step 2 only: PC on the microbes, optionally augmented with pre-computed latents.

Takes the data section of a config (to rebuild the pre-processed ``X``) and a
``latents.csv`` produced by ``train_ivae.py`` / ``run_pipeline.py`` -- or by any
other representation-learning method, as long as it has a ``sample_id`` column
plus one column per latent.

Examples
--------
    python scripts/run_causal_discovery.py --config configs/toy.yaml --mode observed
    python scripts/run_causal_discovery.py --config configs/toy.yaml --mode augmented \\
        --latents outputs/toy_ivae_only/latents.csv --alpha 0.001
"""

import argparse

import pandas as pd

from cei_ivae.causal import CausalConfig, discover
from cei_ivae.data import load_ground_truth, prepare_data
from cei_ivae.metrics import graph_metrics
from cei_ivae.pipeline import PipelineConfig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--mode", choices=["observed", "augmented"], default="augmented")
    p.add_argument("--latents", default=None, help="CSV with sample_id + latent columns")
    p.add_argument("--alpha", type=float, default=None)
    p.add_argument("--indep-test", default=None)
    p.add_argument("--out", default=None, help="CSV edge list to write")
    a = p.parse_args()

    cfg = PipelineConfig.from_yaml(a.config)
    ccfg: CausalConfig = cfg.causal
    if a.alpha is not None:
        ccfg.alpha = a.alpha
    if a.indep_test:
        ccfg.indep_test = a.indep_test
    data = prepare_data(cfg.data)

    Z, names = None, None
    if a.mode == "augmented":
        if not a.latents:
            p.error("--latents is required for --mode augmented")
        lat = pd.read_csv(a.latents)
        id_col = cfg.data.id_column or "sample_id"
        lat = lat.set_index(id_col).loc[data.sample_ids]          # align rows
        Z, names = lat.to_numpy(), list(lat.columns)

    res = discover(data.X, data.feature_names, Z, names, mode=a.mode, config=ccfg)
    print(res.graph)
    if res.latent_children:
        for z, ch in res.latent_children.items():
            print(f"  {z} -> {ch}")
    if cfg.data.ground_truth:
        gt = load_ground_truth(cfg.data.ground_truth)
        m = graph_metrics(gt.adj_microbes, res.feature_graph.adj, data.feature_names)
        print({k: v for k, v in m.items() if not isinstance(v, list)})
        print("spurious:", m["extra_edges"])
        print("missed:  ", m["missing_edges"])
    if a.out:
        res.graph.to_frame().to_csv(a.out, index=False)
        print(f"edge list written to {a.out}")


if __name__ == "__main__":
    main()
