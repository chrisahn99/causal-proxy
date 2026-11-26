#!/usr/bin/env python
"""How good must a confounder proxy be for PC on [X, proxy] to remove the spurious edges?

No iVAE here: the proxy is the *true* hidden factor plus independent noise,
``H_r = H + noise`` with ``corr(H_r, H) = r`` (what an iVAE with MCC = r would give
in the best case). For several sample sizes n and qualities r, PC on [X, H_r] is
scored against the true DAG. The result is a "required MCC" curve: the proxy
quality at which residual confounding stops being detectable, as a function of n.

Example
-------
    python synthetic_microbiome/scripts/proxy_quality_curve.py --out synthetic_microbiome/docs/failure_modes/proxy_quality_curve.csv
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # synthetic_microbiome/ (package smb)

import argparse
import warnings

import numpy as np
import pandas as pd

from cei_ivae.causal import CausalConfig, discover
from cei_ivae.data import make_toy_microbiome
from cei_ivae.data.preprocessing import standardize
from smb.evaluate import Truth, graph_scores

warnings.filterwarnings("ignore")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", nargs="+", type=int, default=[300, 1000, 3000, 10000, 30000])
    p.add_argument("--r", nargs="+", type=float, default=[0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.0])
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--hidden-strength", nargs="+", type=float, default=[1.0])
    p.add_argument("--out", default="synthetic_microbiome/docs/failure_modes/proxy_quality_curve.csv")
    a = p.parse_args()

    rows = []
    for hs in a.hidden_strength:
        for n in a.n:
            for seed in a.seeds:
                toy = make_toy_microbiome(n_samples=n, n_hidden=3, hidden_children=5, noise_std=0.3,
                                          hidden_strength=hs, seed=seed)
                X = standardize(toy.df[toy.feature_cols]).to_numpy()
                import tempfile, os
                with tempfile.TemporaryDirectory() as d:
                    toy.save(d, "t")
                    truth = Truth(os.path.join(d, "t_ground_truth.npz"))
                rng = np.random.default_rng(seed)
                eps = rng.standard_normal(toy.hidden.shape)
                for r in a.r:
                    sd = toy.hidden.std(0) * np.sqrt(max(1 / r ** 2 - 1, 0.0))
                    Hr = toy.hidden + sd * eps
                    res = discover(X, toy.feature_cols, Hr, ["H1", "H2", "H3"], mode="augmented",
                                   config=CausalConfig(alpha=a.alpha))
                    s = graph_scores(truth, res.feature_graph.adj)
                    rows.append(dict(hidden_strength=hs, n=n, seed=seed, r=r, **s))
            print(f"strength {hs} n={n} done")
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(df.groupby(["hidden_strength", "n", "r"])[["skel_f1", "frac_confounded_pairs_linked"]].mean()
          .unstack("r").round(2).to_string())


if __name__ == "__main__":
    main()
