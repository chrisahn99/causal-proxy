#!/usr/bin/env python
"""Null-proxy controls: how much of the pipeline's "deconfounding" survives latents that carry no H?

Augmented PC (latents as ordinary nodes, tier 0) removes an edge as soon as *one* tested set
gives independence. Extra nodes give PC more tests per pair, so they can remove edges whatever
they contain. On the linear OFAT datasets this script runs the pipeline PC (causal-learn,
Fisher-z, alpha = 0.01, tiers) with 3 latents that contain no information on H:

    null_noise    3 columns of independent N(0, 1) noise
    null_randproj 3 random projections of the standardised X (a function of X, no H targeting)
    null_resid    the part of 3 random projections of X that is orthogonal to H (in-sample OLS):
                  a function of X with *exactly* no linear H content

    python synthetic_microbiome/scripts/proxy_controls.py --corpus synthetic_microbiome/results/failure_ofat synthetic_microbiome/results/failure_reps \
        --out synthetic_microbiome/docs/failure_modes/proxy_controls.csv --workers 4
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


def job(args):
    warnings.filterwarnings("ignore")
    os.environ["OMP_NUM_THREADS"] = "1"
    from cei_ivae.causal import CausalConfig, discover
    from cei_ivae.failure_modes import DatasetSpec, load_dataset
    from smb.evaluate import Truth, graph_scores
    from cei_ivae.failure_modes.strategies import resolve_max_k

    corpus, dataset_id, alpha, n_rep = args
    card = json.loads((Path(corpus) / "datasets" / f"{dataset_id}.json").read_text())
    spec = DatasetSpec.from_dict(card["spec"])
    ds = load_dataset(spec)
    truth = Truth(spec.ground_truth).align(ds.observed)
    X, H = ds.X, truth.H
    n, p = X.shape
    out = []
    cfg = CausalConfig(alpha=alpha, indep_test="fisherz", max_k=resolve_max_k("auto", p + 3))
    Hc = np.column_stack([H, np.ones(n)])
    for rep in range(n_rep):
        rng = np.random.default_rng(100 + rep)
        R = X @ rng.standard_normal((p, 3))
        sets = {"null_noise": rng.standard_normal((n, 3)), "null_randproj": R,
                "null_resid": R - Hc @ np.linalg.lstsq(Hc, R, rcond=None)[0]}
        for method, Z in sets.items():
            res = discover(X, ds.observed, Z, ["L1", "L2", "L3"], mode="augmented", config=cfg)
            out.append(dict(dataset_name=card["name"], method=method, rep=rep,
                            **graph_scores(truth, res.feature_graph.adj)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", nargs="+", required=True)
    ap.add_argument("--out", default="synthetic_microbiome/docs/failure_modes/proxy_controls.csv")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--exclude", default="mechanism|output")
    a = ap.parse_args()
    from cei_ivae.failure_modes import CorpusStore
    jobs = []
    for corpus in a.corpus:
        led = CorpusStore(corpus).ledger()
        sel = led[(led.status == "ok") & led.dataset_name.str.startswith("ofat__")]
        sel = sel[~sel.dataset_name.str.contains(a.exclude)] if a.exclude else sel
        jobs += [(corpus, did, a.alpha, a.reps) for did in sorted(sel.dataset_id.unique())]
    print(f"{len(jobs)} datasets", flush=True)
    with get_context("spawn").Pool(a.workers) as pool:
        rows = [r for res in pool.imap_unordered(job, jobs) for r in res]
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(df.groupby("method")[["skel_f1", "skel_precision", "skel_recall",
                                "frac_confounded_pairs_linked"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
