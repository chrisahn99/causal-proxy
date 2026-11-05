#!/usr/bin/env python
"""Step 1 only: train an iVAE and export the latent representation.

Uses the ``data``, ``model`` and ``training`` sections of a pipeline config.
Writes ``model.pt``, ``latents.csv``, ``loadings.csv`` and ``history.csv`` into
``<output.dir>/<run-name>/``. The latents can then be fed to any causal
discovery tool (see ``scripts/run_causal_discovery.py``) or analysed elsewhere.

Example
-------
    python scripts/train_ivae.py --config configs/toy.yaml --run-name toy_ivae_only
"""

import argparse
from pathlib import Path

import pandas as pd

from cei_ivae.causal import latent_loadings
from cei_ivae.data import load_ground_truth, prepare_data
from cei_ivae.metrics import mean_corr_coef
from cei_ivae.pipeline import PipelineConfig
from cei_ivae.training import encode_latents, save_model, train_ivae
from cei_ivae.utils import save_yaml


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--run-name", default="ivae_only")
    a = p.parse_args()

    cfg = PipelineConfig.from_yaml(a.config)
    data = prepare_data(cfg.data)
    print(data.summary())
    gt = load_ground_truth(cfg.data.ground_truth) if cfg.data.ground_truth else None
    tr = train_ivae(data.X, data.U, cfg.model, cfg.training, Z_true=gt.hidden if gt is not None else None)
    Z = encode_latents(tr.model, data.X, data.U)
    names = [f"z{i + 1}" for i in range(Z.shape[1])]

    out = Path(cfg.output_dir) / a.run_name
    out.mkdir(parents=True, exist_ok=True)
    save_yaml(cfg.to_dict(), out / "config.yaml")
    save_model(tr.model, out / "model.pt", extra=dict(feature_names=data.feature_names, aux_names=data.aux_names))
    lat = pd.DataFrame(Z, columns=names)
    lat.insert(0, "sample_id", data.sample_ids)
    lat.to_csv(out / "latents.csv", index=False)
    latent_loadings(tr.model, Z, data.feature_names, names).to_csv(out / "loadings.csv")
    pd.DataFrame(tr.history).to_csv(out / "history.csv", index_label="epoch")
    print(f"best epoch {tr.best_epoch} | held-out -ELBO {tr.best_val_loss:.4f}")
    if gt is not None:
        print(f"MCC(true H, Z) = {mean_corr_coef(gt.hidden, Z):.3f}")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
