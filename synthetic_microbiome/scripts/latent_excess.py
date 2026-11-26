#!/usr/bin/env python
"""How much of the saved iVAE latents is NOT explained by the true H, and does it predict lost recall?

For each dataset of the cross-fitting study, load the saved latents of the pipeline run
(oracle u, k = 3, seed 0, alpha = 0.01) and compute ``z_from_h_r2``: mean over latents of the
R^2 of z_l regressed on H (1 = every latent lives in span(H); low = latents carry variance
that H does not explain, i.e. microbe-specific signal). Joined to synthetic_microbiome/docs/failure_modes/crossfit.csv.

    python synthetic_microbiome/scripts/latent_excess.py --corpus synthetic_microbiome/results/failure_ofat synthetic_microbiome/results/failure_reps
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # synthetic_microbiome/ (package smb)
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", nargs="+", required=True)
    ap.add_argument("--crossfit", default="synthetic_microbiome/docs/failure_modes/crossfit.csv")
    ap.add_argument("--out", default="synthetic_microbiome/docs/failure_modes/crossfit_latent_excess.csv")
    a = ap.parse_args()
    from cei_ivae.failure_modes import CorpusStore, DatasetSpec
    from smb.evaluate import Truth
    rows = []
    for corpus in a.corpus:
        led = CorpusStore(corpus).ledger()
        sel = led[(led.status == "ok") & (led.aux_strategy == "col:age_group+diet") & (led.latent_strategy == "fixed:3")
                  & (led.seed == 0) & (led.alpha == 0.01) & (led.ivae_preset == "base")
                  & led.dataset_name.str.startswith("ofat__")]
        for _, r in sel.iterrows():
            card = json.loads((Path(corpus) / "datasets" / f"{r.dataset_id}.json").read_text())
            H = Truth(DatasetSpec.from_dict(card["spec"]).ground_truth).H
            Z = np.load(Path(corpus) / r.run_dir / "latents.npz")["Z"]
            Hc = np.column_stack([H, np.ones(len(H))])
            res = Z - Hc @ np.linalg.lstsq(Hc, Z, rcond=None)[0]
            r2 = 1 - res.var(0) / Z.var(0)
            rows.append(dict(dataset_name=r.dataset_name, z_from_h_r2=float(r2.mean()), z_from_h_r2_min=float(r2.min())))
    ex = pd.DataFrame(rows).drop_duplicates("dataset_name")
    cf = pd.read_csv(a.crossfit).pivot_table(index="dataset_name", columns="method", values="skel_recall")
    d = ex.set_index("dataset_name").join(cf, how="inner")
    d["recall_loss_vs_lin"] = d["lin_in"] - d["ivae_in"]
    d["recall_loss_vs_naive"] = d["naive"] - d["ivae_in"]
    d.to_csv(a.out)
    for t in ("recall_loss_vs_lin", "recall_loss_vs_naive"):
        rho, p = spearmanr(d.z_from_h_r2, d[t])
        print(f"spearman(z_from_h_r2, {t}) = {rho:.2f} (p={p:.1e}, n={len(d)})")
    q = pd.qcut(d.z_from_h_r2, 4)
    print(d.groupby(q, observed=True)[["ivae_in", "lin_in", "naive", "recall_loss_vs_lin"]].mean().round(3))
    d["regime"] = d.index.str.extract(r"ofat__(.+)__r\d", expand=False)
    print(d.groupby("regime")[["z_from_h_r2", "recall_loss_vs_lin"]].mean().round(2).sort_values("z_from_h_r2").to_string())


if __name__ == "__main__":
    main()
