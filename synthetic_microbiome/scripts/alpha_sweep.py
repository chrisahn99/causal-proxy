#!/usr/bin/env python
"""Can a stricter CI-test level compensate for an imperfect confounder proxy?

Mechanism A of the failure-mode study: with many samples the CI tests detect
the small part of H that ẑ misses. A smaller alpha lowers the power of every
test. This script re-runs PC (Fisher-z) on the *saved* latents of a corpus at a
range of alphas, alongside naive PC on X and oracle PC on [X, H], and scores
each graph against the truth. No retraining.

Example
-------
    python synthetic_microbiome/scripts/alpha_sweep.py --corpus synthetic_microbiome/results/failure_ofat synthetic_microbiome/results/failure_reps \
        --out synthetic_microbiome/docs/failure_modes/alpha_sweep.csv --workers 4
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

ALPHAS = [1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-12]


def job(args):
    warnings.filterwarnings("ignore")
    os.environ["OMP_NUM_THREADS"] = "1"
    from cei_ivae.causal import CausalConfig, discover
    from cei_ivae.failure_modes import DatasetSpec, load_dataset
    from smb.evaluate import Truth, graph_scores

    corpus, dataset_id, runs = args
    card = json.loads((Path(corpus) / "datasets" / f"{dataset_id}.json").read_text())
    spec = DatasetSpec.from_dict(card["spec"])
    ds = load_dataset(spec)
    truth = Truth(spec.ground_truth).align(ds.observed)
    k_tot = len(ds.observed) + 3
    max_k = None if k_tot <= 20 else (3 if k_tot <= 50 else 2)
    sets = [("naive", None), ("oracle", truth.H)]
    sets += [(f"latents:{aux}", np.load(Path(corpus) / rd / "latents.npz")["Z"]) for aux, rd in runs]
    out = []
    for alpha in ALPHAS:
        cfg = CausalConfig(alpha=alpha, indep_test="fisherz", max_k=max_k)
        for method, L in sets:
            if L is None:
                res = discover(ds.X, ds.observed, mode="observed", config=cfg)
            else:
                res = discover(ds.X, ds.observed, L, [f"L{i + 1}" for i in range(L.shape[1])], mode="augmented",
                               config=cfg)
            out.append(dict(dataset_name=card["name"], alpha=alpha, method=method, n=len(ds.X),
                            **graph_scores(truth, res.feature_graph.adj)))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", nargs="+", required=True)
    p.add_argument("--out", default="synthetic_microbiome/docs/failure_modes/alpha_sweep.csv")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--exclude", default="mechanism|output|noise_dist", help="regex of dataset names to skip")
    a = p.parse_args()

    from cei_ivae.failure_modes import CorpusStore
    jobs = []
    for corpus in a.corpus:
        led = CorpusStore(corpus).ledger()
        sel = led[(led.status == "ok") & (led.latent_strategy == "fixed:3") & (led.seed == 0) & (led.alpha == 0.01)
                  & led.aux_strategy.isin(["col:age_group+diet", "none"]) & (led.ivae_preset == "base")]
        sel = sel[~sel.dataset_name.str.contains(a.exclude)] if a.exclude else sel
        for did, g in sel.groupby("dataset_id"):
            jobs.append((corpus, did, list(zip(g.aux_strategy, g.run_dir))))
    print(f"{len(jobs)} datasets")
    with get_context("spawn").Pool(a.workers) as pool:
        rows = [r for res in pool.imap_unordered(job, jobs) for r in res]
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(df.groupby(["method", "alpha"])[["skel_f1", "skel_precision", "skel_recall",
                                          "frac_confounded_pairs_linked"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
