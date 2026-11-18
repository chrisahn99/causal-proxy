#!/usr/bin/env python
"""Does cross-fitting the encoder fix the over-conditioning of PC on [X, z_hat]?

Mechanism B of the failure-mode study: z_hat = g(x, u) is computed from the very
variables PC tests, and conditioning on it erases true edges (recall 0.66 -> 0.43).
The textbook remedy for "a nuisance estimate fitted on the same samples" is
cross-fitting: the representation of a sample comes from an encoder trained
*without* that sample. This script tests it. On each dataset (oracle u, k = 3,
preset ``base``, Fisher-z, alpha = 0.01) it builds:

full sample (n rows)
    naive        PC on X
    oracle       PC on [H, X]
    oracle_r0.99 PC on [H + noise, X], corr 0.99, noise independent of X
    ivae_in      iVAE trained on all rows, encodes all rows (= the pipeline)
    ivae_cf2/5   K-fold cross-fitting: rows of fold f are encoded by the iVAE trained on the
                 other folds; every fold model is mapped to common coordinates by an affine
                 map fitted (OLS) between its encodings and the fold-1 model's on all rows
    lin_in       best *linear* function of (x, u) for H: OLS fit of H on [1, X, U], in-sample
    lin_cf2      same, 2-fold cross-fitted
half sample (rows of fold B only, n/2): clean sample splitting, no stitching
    naive_half, oracle_half
    ivae_in_half   iVAE trained on all rows (incl. B), encodes B
    ivae_split     iVAE trained on fold A only, encodes B
    lin_in_half, lin_split

``lin_*`` is a control: the population-optimal linear proxy for H that is a
function of the observed data. If even it over-conditions, the problem is that
z_hat is a function of X, not that the encoder over-fits, and cross-fitting cannot help.

Example
-------
    python synthetic_microbiome/scripts/crossfit_encoders.py --corpus synthetic_microbiome/results/failure_ofat synthetic_microbiome/results/failure_reps \
        --out synthetic_microbiome/docs/failure_modes/crossfit.csv --workers 5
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

AUX = [{"column": "age_group", "type": "categorical"}, {"column": "diet", "type": "categorical"}]


def _train(X, U, k, seed):
    from cei_ivae.failure_modes.grid import BUILTIN_PRESETS
    from cei_ivae.failure_modes.runner import build_configs
    from cei_ivae.training import train_ivae
    mc, tc = build_configs(BUILTIN_PRESETS["base"], k, seed)
    tc.device = "cpu"
    return train_ivae(X, U, mc, tc).model


def _encode(model, X, U):
    from cei_ivae.training import encode_latents
    return encode_latents(model, X, U)


def _affine(src, dst):
    """OLS map src -> dst (with intercept), returns a function."""
    A = np.column_stack([src, np.ones(len(src))])
    coef, *_ = np.linalg.lstsq(A, dst, rcond=None)
    return lambda Z: np.column_stack([Z, np.ones(len(Z))]) @ coef


def crossfit_latents(X, U, k, folds, seed):
    """K-fold cross-fitted encodings, in the coordinates of the first fold model."""
    models = [_train(X[folds != f], U[folds != f], k, seed) for f in range(folds.max() + 1)]
    ref = _encode(models[0], X, U)
    Z = np.zeros((len(X), k))
    for f, m in enumerate(models):
        enc = _encode(m, X, U)
        to_ref = _affine(enc, ref) if f else (lambda Z_: Z_)
        Z[folds == f] = to_ref(enc[folds == f])
    return Z, models


def lin_proxy(train_rows, X, U, H):
    D = np.column_stack([np.ones(len(X)), X, U])
    coef, *_ = np.linalg.lstsq(D[train_rows], H[train_rows], rcond=None)
    return D @ coef


def job(args):
    warnings.filterwarnings("ignore")
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)
    from cei_ivae.causal import CausalConfig, discover
    from cei_ivae.data.auxiliary import encode_auxiliary
    from cei_ivae.failure_modes import DatasetSpec, load_dataset
    from smb.evaluate import Truth, graph_scores
    from cei_ivae.failure_modes.strategies import resolve_max_k

    corpus, dataset_id, k, alpha, seed = args
    card = json.loads((Path(corpus) / "datasets" / f"{dataset_id}.json").read_text())
    spec = DatasetSpec.from_dict(card["spec"])
    ds = load_dataset(spec)
    truth = Truth(spec.ground_truth).align(ds.observed)
    X, H = ds.X, truth.H
    U, _ = encode_auxiliary(ds.frame, AUX)
    n = len(X)
    rng = np.random.default_rng(seed)
    folds2 = rng.permutation(np.arange(n) % 2)
    folds5 = rng.permutation(np.arange(n) % 5)
    B = folds2 == 1                                           # half-sample rows (fold B)

    m_all = _train(X, U, k, seed)
    Z_in = _encode(m_all, X, U)
    Z_cf2, m2 = crossfit_latents(X, U, k, folds2, seed)
    Z_cf5, _ = crossfit_latents(X, U, k, folds5, seed)
    Z_split = _encode(m2[1], X, U)                            # model trained on fold A (folds != 1)
    L_in = lin_proxy(np.ones(n, bool), X, U, H)
    L_cf2 = np.zeros_like(H)
    for f in (0, 1):
        L_cf2[folds2 == f] = lin_proxy(folds2 != f, X, U, H)[folds2 == f]
    L_split = lin_proxy(~B, X, U, H)
    sd = H.std(0) * np.sqrt(1 / 0.99 ** 2 - 1)
    H_r99 = H + sd * rng.standard_normal(H.shape)

    def span_r2(Z, rows):
        Zc = np.column_stack([Z[rows], np.ones(rows.sum())])
        Hc = H[rows] - H[rows].mean(0)
        res = Hc - Zc @ np.linalg.lstsq(Zc, Hc, rcond=None)[0]
        return float(np.mean(1 - res.var(0) / Hc.var(0)))

    allr = np.ones(n, bool)
    sets = [("naive", None, allr), ("oracle", H, allr), ("oracle_r0.99", H_r99, allr),
            ("ivae_in", Z_in, allr), ("ivae_cf2", Z_cf2, allr), ("ivae_cf5", Z_cf5, allr),
            ("lin_in", L_in, allr), ("lin_cf2", L_cf2, allr),
            ("naive_half", None, B), ("oracle_half", H, B), ("ivae_in_half", Z_in, B),
            ("ivae_split", Z_split, B), ("lin_in_half", L_in, B), ("lin_split", L_split, B)]
    out = []
    for method, Z, rows in sets:
        p_tot = X.shape[1] + (0 if Z is None else Z.shape[1])
        cfg = CausalConfig(alpha=alpha, indep_test="fisherz", max_k=resolve_max_k("auto", p_tot))
        if Z is None:
            res = discover(X[rows], ds.observed, mode="observed", config=cfg)
        else:
            res = discover(X[rows], ds.observed, Z[rows], [f"L{i + 1}" for i in range(Z.shape[1])],
                           mode="augmented", config=cfg)
        out.append(dict(dataset_name=card["name"], method=method, n_rows=int(rows.sum()),
                        span_r2=(np.nan if Z is None else span_r2(Z, rows)),
                        **graph_scores(truth, res.feature_graph.adj)))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", nargs="+", required=True)
    p.add_argument("--out", default="synthetic_microbiome/docs/failure_modes/crossfit.csv")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--exclude", default="mechanism|output", help="regex of dataset names to skip")
    p.add_argument("--limit", type=int, default=0, help="only the first N datasets (smoke test)")
    a = p.parse_args()

    from cei_ivae.failure_modes import CorpusStore
    jobs = []
    for corpus in a.corpus:
        led = CorpusStore(corpus).ledger()
        sel = led[(led.status == "ok") & led.dataset_name.str.startswith("ofat__")]
        sel = sel[~sel.dataset_name.str.contains(a.exclude)] if a.exclude else sel
        jobs += [(corpus, did, a.k, a.alpha, 0) for did in sorted(sel.dataset_id.unique())]
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"{len(jobs)} datasets", flush=True)
    rows = []
    with get_context("spawn").Pool(a.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(job, jobs)):
            rows += res
            if (i + 1) % 10 == 0:
                print(f"{i + 1}/{len(jobs)} done", flush=True)
                pd.DataFrame(rows).to_csv(a.out, index=False)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(df.groupby("method")[["skel_f1", "skel_precision", "skel_recall", "frac_confounded_pairs_linked",
                                "span_r2"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
