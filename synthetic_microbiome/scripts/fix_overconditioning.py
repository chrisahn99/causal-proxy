#!/usr/bin/env python
"""Candidate fixes for over-conditioning (mechanism B): keep only confounder variance in z_hat.

The cross-fitting study (scripts/crossfit_encoders.py) showed that true edges are lost when the
latents carry taxon-specific variance (k > #H, weak confounding, high noise). This script tests
fixes on the linear OFAT datasets (oracle u, preset ``base``, Fisher-z, alpha = 0.01).

Part 1 -- pipeline PC (causal-learn, augmented, latents in tier 0), as in the main study:
    ivae_k3          the pipeline (k = 3)
    ivae_kK          k = true number of hidden factors (ceiling for any k-selection rule)
    ivae_kPA         k = parallel analysis (Horn) on corr(X): eigenvalues above the 95th
                     percentile of those of independent Gaussian data of the same n, p
    ivae_k3_prune    k = 3, then drop "single-taxon" latents
    ivae_k5_prune    k = 5 (deliberately too many), then drop single-taxon latents
  Pruning rule (no truth): latent l is single-taxon if fewer than 2 taxa have
  corr(z_l, x_j)^2 >= ``--breadth-frac`` x max_j corr(z_l, x_j)^2. A confounder hits several taxa.

Part 2 -- skeleton-only PC that *always* conditions on a latent block C_ab, which may depend on
the tested pair (a, b) (own implementation of stable PC skeleton + Fisher-z):
    sk_naive         C = {}
    sk_oracle        C = H
    sk_ivae          C = z_hat (k = 3)
    sk_ivae_lpo_lin  C = linear prediction of z_hat from [X without a, b ; U]: the part of z_hat
                     that does not use x_a, x_b (linear leave-pair-out)
    sk_oracle_r0.99  C = H + independent noise (corr 0.99)
    sk_hlin          C = linear E[H | X, U] (uses the truth: best linear proxy, a function of X)
    sk_hlin_lpo      C = linear E[H | X without a, b ; U] (best linear leave-pair-out proxy)
    sk_ivae_lpo      C = z_hat of an iVAE trained on X without columns a, b (true leave-pair-out;
                     only with --lpo, expensive: one iVAE per pair)

Example
-------
    python synthetic_microbiome/scripts/fix_overconditioning.py --corpus synthetic_microbiome/results/failure_ofat synthetic_microbiome/results/failure_reps \
        --out synthetic_microbiome/docs/failure_modes/fix_overcond.csv --workers 5
    python synthetic_microbiome/scripts/fix_overconditioning.py --corpus synthetic_microbiome/results/failure_ofat --lpo \
        --only "baseline|n_hidden__[12]|noise_std|hidden_strength__0" --out synthetic_microbiome/docs/failure_modes/fix_lpo.csv
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # synthetic_microbiome/ (package smb)

import argparse
import itertools
import json
import os
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

AUX = [{"column": "age_group", "type": "categorical"}, {"column": "diet", "type": "categorical"}]


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def train_encode(X, U, k, seed=0):
    from cei_ivae.failure_modes.grid import BUILTIN_PRESETS
    from cei_ivae.failure_modes.runner import build_configs
    from cei_ivae.training import encode_latents, train_ivae
    mc, tc = build_configs(BUILTIN_PRESETS["base"], k, seed)
    tc.device = "cpu"
    return encode_latents(train_ivae(X, U, mc, tc).model, X, U)


def parallel_analysis(X, n_sim=20, q=95, seed=0):
    n, p = X.shape
    ev = np.sort(np.linalg.eigvalsh(np.corrcoef(X, rowvar=False)))[::-1]
    rng = np.random.default_rng(seed)
    sims = np.stack([np.sort(np.linalg.eigvalsh(np.corrcoef(rng.standard_normal((n, p)), rowvar=False)))[::-1]
                     for _ in range(n_sim)])
    thr = np.percentile(sims, q, axis=0)
    above = ev > thr
    k = int(np.argmin(above)) if not above.all() else p    # leading run of eigenvalues above threshold
    return int(min(max(k, 1), p - 1))


def single_taxon(Z, X, frac):
    """Boolean mask of latents whose correlation footprint is concentrated on < 2 taxa."""
    C = np.corrcoef(Z, X, rowvar=False)[:Z.shape[1], Z.shape[1]:] ** 2       # (k, p)
    breadth = (C >= frac * C.max(1, keepdims=True)).sum(1)
    return breadth < 2


def span_r2(Z, H):
    Zc = np.column_stack([Z, np.ones(len(Z))])
    Hc = H - H.mean(0)
    res = Hc - Zc @ np.linalg.lstsq(Zc, Hc, rcond=None)[0]
    return float(np.mean(1 - res.var(0) / Hc.var(0)))


def z_from_h_r2(Z, H):
    Hc = np.column_stack([H, np.ones(len(H))])
    res = Z - Hc @ np.linalg.lstsq(Hc, Z, rcond=None)[0]
    return float(np.mean(1 - res.var(0) / Z.var(0)))


# ----------------------------------------------------------------------------
# skeleton PC with a pair-dependent, always-conditioned latent block
# ----------------------------------------------------------------------------
def fisher_p(X, i, j, S, C):
    """p-value of x_i _||_ x_j | x_S, C (Fisher z on the partial correlation)."""
    cols = [X[:, i], X[:, j]] + [X[:, s] for s in S]
    M = np.column_stack(cols + ([C] if C is not None and C.shape[1] else []))
    P = np.linalg.pinv(np.cov(M, rowvar=False))
    r = -P[0, 1] / np.sqrt(P[0, 0] * P[1, 1])
    r = np.clip(r, -0.999999, 0.999999)
    dof = len(X) - (M.shape[1] - 2) - 3
    z = 0.5 * np.sqrt(max(dof, 1)) * np.log((1 + r) / (1 - r))
    return 2 * (1 - norm.cdf(abs(z)))


def skeleton_pc(X, cond, alpha=0.01, max_k=None):
    """Stable PC skeleton on the columns of X; ``cond(a, b)`` returns the latent block for pair (a, b)."""
    p = X.shape[1]
    adj = np.ones((p, p), bool)
    np.fill_diagonal(adj, False)
    cache = {}

    def C(a, b):
        key = (min(a, b), max(a, b))
        if key not in cache:
            cache[key] = cond(*key)
        return cache[key]

    level = 0
    while True:
        snap = adj.copy()
        any_test = False
        for i in range(p):
            for j in range(p):
                if i == j or not adj[i, j]:
                    continue
                nb = [k for k in np.flatnonzero(snap[i]) if k != j]
                if len(nb) < level:
                    continue
                any_test = True
                for S in itertools.combinations(nb, level):
                    if fisher_p(X, i, j, S, C(i, j)) > alpha:
                        adj[i, j] = adj[j, i] = False
                        break
        level += 1
        if not any_test or (max_k is not None and level > max_k):
            break
    return adj.astype(int)


# ----------------------------------------------------------------------------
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

    corpus, dataset_id, alpha, frac, do_lpo, do_part1 = args
    card = json.loads((Path(corpus) / "datasets" / f"{dataset_id}.json").read_text())
    spec = DatasetSpec.from_dict(card["spec"])
    ds = load_dataset(spec)
    truth = Truth(spec.ground_truth).align(ds.observed)
    X, H = ds.X, truth.H
    U, _ = encode_auxiliary(ds.frame, AUX)
    n, p = X.shape
    K = H.shape[1]
    out = []

    def score(method, est, Z=None, **extra):
        row = dict(dataset_name=card["name"], method=method, K=K, **extra, **graph_scores(truth, est))
        if Z is not None and Z.shape[1]:
            row.update(k_used=Z.shape[1], span_r2=span_r2(Z, H), z_from_h_r2=z_from_h_r2(Z, H))
        elif Z is not None:
            row.update(k_used=0)
        out.append(row)

    lat = {3: train_encode(X, U, 3)}
    k_pa = parallel_analysis(X)

    if do_part1:
        for kk in {K, k_pa, 5}:
            if kk not in lat:
                lat[kk] = train_encode(X, U, kk)

        def pipeline_pc(Z):
            if Z.shape[1] == 0:
                return discover(X, ds.observed, mode="observed",
                                config=CausalConfig(alpha=alpha, max_k=resolve_max_k("auto", p))).feature_graph.adj
            cfg = CausalConfig(alpha=alpha, indep_test="fisherz", max_k=resolve_max_k("auto", p + Z.shape[1]))
            return discover(X, ds.observed, Z, [f"L{i + 1}" for i in range(Z.shape[1])], mode="augmented",
                            config=cfg).feature_graph.adj

        score("ivae_k3", pipeline_pc(lat[3]), lat[3])
        score("ivae_kK", pipeline_pc(lat[K]), lat[K])
        score("ivae_kPA", pipeline_pc(lat[k_pa]), lat[k_pa], k_pa=k_pa)
        for kk in (3, 5):
            Z = lat[kk]
            drop = single_taxon(Z, X, frac)
            # was a dropped latent really junk? (R^2 of the latent on H)
            junk = [z_from_h_r2(Z[:, [l]], H) for l in np.flatnonzero(drop)]
            score(f"ivae_k{kk}_prune", pipeline_pc(Z[:, ~drop]), Z[:, ~drop], n_dropped=int(drop.sum()),
                  dropped_mean_h_r2=float(np.mean(junk)) if junk else np.nan,
                  kept_mean_h_r2=(z_from_h_r2(Z[:, ~drop], H) if (~drop).any() else np.nan))

    # ---- part 2: skeleton PC with always-conditioned latent blocks
    max_k = resolve_max_k("auto", p)
    Z3 = lat[3]
    D = np.column_stack([np.ones(n), X, U])

    def lpo_lin(a, b):
        keep = [c for c in range(D.shape[1]) if c not in (1 + a, 1 + b)]
        return D[:, keep] @ np.linalg.lstsq(D[:, keep], Z3, rcond=None)[0]

    def hlin(a, b, drop):
        keep = [c for c in range(D.shape[1]) if c not in drop]
        return D[:, keep] @ np.linalg.lstsq(D[:, keep], H, rcond=None)[0]

    rng = np.random.default_rng(0)
    H_r99 = H + H.std(0) * np.sqrt(1 / 0.99 ** 2 - 1) * rng.standard_normal(H.shape)
    sets = [("sk_naive", lambda a, b: None), ("sk_oracle", lambda a, b: H), ("sk_ivae", lambda a, b: Z3),
            ("sk_ivae_lpo_lin", lpo_lin), ("sk_oracle_r0.99", lambda a, b: H_r99),
            ("sk_hlin", lambda a, b: hlin(a, b, ())), ("sk_hlin_lpo", lambda a, b: hlin(a, b, (1 + a, 1 + b)))]
    if do_lpo:
        def lpo_ivae(a, b):
            keep = [c for c in range(p) if c not in (a, b)]
            return train_encode(X[:, keep], U, 3)
        sets.append(("sk_ivae_lpo", lpo_ivae))
    for method, cond in sets:
        score(method, skeleton_pc(X, cond, alpha, max_k))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", nargs="+", required=True)
    ap.add_argument("--out", default="synthetic_microbiome/docs/failure_modes/fix_overcond.csv")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--breadth-frac", type=float, default=0.5)
    ap.add_argument("--exclude", default="mechanism|output")
    ap.add_argument("--only", default="", help="regex: keep only these dataset names")
    ap.add_argument("--max-p", type=int, default=0, help="skip datasets with more taxa (for --lpo)")
    ap.add_argument("--lpo", action="store_true", help="also train one iVAE per pair (slow)")
    ap.add_argument("--no-part1", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    from cei_ivae.failure_modes import CorpusStore
    jobs = []
    for corpus in a.corpus:
        led = CorpusStore(corpus).ledger()
        sel = led[(led.status == "ok") & led.dataset_name.str.startswith("ofat__")]
        if a.exclude:
            sel = sel[~sel.dataset_name.str.contains(a.exclude)]
        if a.only:
            sel = sel[sel.dataset_name.str.contains(a.only)]
        if a.max_p:
            sel = sel[sel.n_observed <= a.max_p]
        jobs += [(corpus, did, a.alpha, a.breadth_frac, a.lpo, not a.no_part1)
                 for did in sorted(sel.dataset_id.unique())]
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
    cols = [c for c in ["skel_f1", "skel_precision", "skel_recall", "frac_confounded_pairs_linked", "k_used",
                        "span_r2", "z_from_h_r2", "n_dropped", "dropped_mean_h_r2"] if c in df]
    print(df.groupby("method", sort=False)[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()
