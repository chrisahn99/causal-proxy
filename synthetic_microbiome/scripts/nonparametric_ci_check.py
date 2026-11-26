#!/usr/bin/env python
"""Is the failure in non-linear / compositional regimes due to the Fisher-z test?

For a few regimes of the failure corpus, re-run PC with a non-parametric CI test
(RCIT, on a random subsample) and with Fisher-z, for three node sets:

* ``naive``  : X only
* ``oracle`` : [X, H_true]
* ``ivae``   : [X, ẑ], the latents saved by the OFAT corpus (oracle u, k = 3, seed 0)

and score the observed subgraph against the truth.

Example
-------
    python synthetic_microbiome/scripts/nonparametric_ci_check.py --corpus synthetic_microbiome/results/failure_ofat --data synthetic_microbiome/data/failure_corpus \
        --out synthetic_microbiome/docs/failure_modes/nonparametric_ci.csv --workers 3
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # synthetic_microbiome/ (package smb)

import argparse
import json
import os
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

REGIMES = ["baseline__base", "mechanism__nonlinear", "hidden_mechanism__nonlinear", "output__compositional"]


def job(args):
    warnings.filterwarnings("ignore")
    os.environ["OMP_NUM_THREADS"] = "1"
    from cei_ivae.causal import CausalConfig, discover
    from cei_ivae.failure_modes import CorpusStore, DatasetSpec, load_dataset
    from smb.evaluate import Truth, graph_scores

    corpus, dataset_id, run_dir, test, max_samples, alpha = args
    card = json.loads((Path(corpus) / "datasets" / f"{dataset_id}.json").read_text())
    spec = DatasetSpec.from_dict(card["spec"])
    ds = load_dataset(spec)
    truth = Truth(spec.ground_truth).align(ds.observed)
    Z = np.load(Path(corpus) / run_dir / "latents.npz")["Z"]
    out = []
    for method, L in (("naive", None), ("oracle", truth.H), ("ivae", Z)):
        cfg = CausalConfig(alpha=alpha, indep_test=test, max_samples=max_samples, seed=0)
        if L is None:
            res = discover(ds.X, ds.observed, mode="observed", config=cfg)
        else:
            res = discover(ds.X, ds.observed, L, [f"L{i + 1}" for i in range(L.shape[1])], mode="augmented",
                           config=cfg)
        out.append(dict(dataset_name=card["name"], test=test, method=method,
                        **graph_scores(truth, res.feature_graph.adj)))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", nargs="+", default=["synthetic_microbiome/results/failure_ofat"])
    p.add_argument("--out", default="synthetic_microbiome/docs/failure_modes/nonparametric_ci.csv")
    p.add_argument("--max-samples", type=int, default=2000)
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()

    from cei_ivae.failure_modes import CorpusStore
    jobs = []
    for corpus in a.corpus:
        led = CorpusStore(corpus).ledger()
        sel = led[(led.status == "ok") & (led.aux_strategy == "col:age_group+diet") & (led.latent_strategy == "fixed:3")
                  & (led.seed == 0) & (led.alpha == a.alpha) & (led.ivae_preset == "base")]
        sel = sel[sel.dataset_name.str.contains("|".join(f"ofat__{r}__" for r in REGIMES))]
        jobs += [(corpus, r.dataset_id, r.run_dir, test, a.max_samples if test != "fisherz" else None, a.alpha)
                 for _, r in sel.iterrows() for test in ("fisherz", "rcit")]
    print(f"{len(jobs)} jobs")
    with get_context("spawn").Pool(a.workers) as pool:
        rows = [r for res in pool.imap_unordered(job, jobs) for r in res]
    df = pd.DataFrame(rows)
    df["regime"] = df.dataset_name.str.extract(r"ofat__(.+)__r\d")[0]
    df.to_csv(a.out, index=False)
    print(df.groupby(["regime", "test", "method"])[["skel_f1", "skel_precision", "skel_recall",
                                                    "frac_confounded_pairs_linked"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
