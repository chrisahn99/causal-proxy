#!/usr/bin/env python
"""Compare hypotheses for the auxiliary variable u (and the latent dimension).

For each candidate ``u`` (a comma-separated list of metadata columns, or
``none`` for a plain VAE) and each latent dimension, train an iVAE on the same
train/validation split and report

* the **held-out negative ELBO** (lower = better; usable on real data),
* the **MCC** to the true hidden factors (only if the config has ground truth).

Examples
--------
    python scripts/sweep_aux.py --config configs/toy.yaml \\
        --aux age_group,diet  diet  sex  none --latent-dims 2 3 4 --seeds 0 1

Categorical columns are assumed unless the column is numeric with > 20 levels
(then it is standardised as continuous).
"""

import argparse
import copy
import itertools

import pandas as pd

from cei_ivae.data import load_ground_truth, load_table, prepare_data
from cei_ivae.metrics import mean_corr_coef
from cei_ivae.pipeline import PipelineConfig
from cei_ivae.training import encode_latents, train_ivae


def aux_specs(df, cols):
    specs = []
    for c in cols:
        numeric = pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 20
        specs.append({"column": c, "type": "continuous" if numeric else "categorical"})
    return specs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--aux", nargs="+", required=True, help="candidates, e.g. age_group,diet sex none")
    p.add_argument("--latent-dims", nargs="+", type=int, default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--out", default="outputs/sweep_aux.csv")
    a = p.parse_args()

    base = PipelineConfig.from_yaml(a.config)
    base.training.log_every = 0
    raw = load_table(base.data.path)
    gt = load_ground_truth(base.data.ground_truth) if base.data.ground_truth else None
    dims = a.latent_dims or [base.model.latent_dim]

    rows = []
    for cand, k, seed in itertools.product(a.aux, dims, a.seeds):
        cols = [] if cand == "none" else cand.split(",")
        cfg = copy.deepcopy(base)
        cfg.data.aux = aux_specs(raw, cols)
        cfg.data.aux_combine = False
        cfg.model.latent_dim = k
        cfg.training.seed = seed
        data = prepare_data(cfg.data, df=raw)
        tr = train_ivae(data.X, data.U, cfg.model, cfg.training)
        row = dict(aux=cand, latent_dim=k, seed=seed, aux_dim=data.U.shape[1],
                   val_neg_elbo=tr.best_val_loss, best_epoch=tr.best_epoch)
        if gt is not None:
            row["mcc"] = mean_corr_coef(gt.hidden, encode_latents(tr.model, data.X, data.U))
        rows.append(row)
        print(row)

    res = pd.DataFrame(rows)
    res.to_csv(a.out, index=False)
    agg = {"val_neg_elbo": "mean"} | ({"mcc": ["mean", "std"]} if gt is not None else {})
    print("\n", res.groupby(["aux", "latent_dim"]).agg(agg).round(3))
    print(f"\nsaved to {a.out}")


if __name__ == "__main__":
    main()
