#!/usr/bin/env python
"""Do reliability signals that need no ground truth predict when the pipeline works?

Input: evaluated experiment-C corpora (``evaluate_synthetic.py`` done). Unit of analysis: one pipeline
setting on one dataset = (dataset, k rule, alpha, CI test), averaged over its seeds.

Outcomes (use the truth; only to *evaluate* the signals):
    ``delta_f1``   pipeline skeleton F1 minus naive PC F1 (same CI test and alpha);
    ``beats``      delta_f1 > 0;
    ``span_r2``    how much of the masked H the latents carry.

Signals (no truth; all computable on real data):
    seed agreement   ``seed_jaccard`` (skeletons of different seeds), ``seed_mcc`` / ``seed_span_r2`` (latents);
    graph            ``edge_ratio`` (pipeline edges / naive PC edges), ``frac_undirected``,
                     ``latent_children_mean``;
    model            ``elbo_per_var`` (held-out -ELBO / p), ``active_frac``, ``max_abs_latent_corr``, ``latent_dim``;
    data             ``n_over_p``, ``r2_self_max``, ``r2_self_mean``, ``log_cond_corr``, ``nonlin_gap``
                     (see :mod:`cei_ivae.benchmarks.signals`).

Reports, per benchmark and pooled: Spearman correlation of every signal with each outcome, the AUC of every
signal for ``beats``, and a depth-2 decision tree for ``beats`` validated (a) with GroupKFold by graph and
(b) across benchmarks (train on one, test on the other). Tables go to ``--out``.

Example
-------
    python scripts/benchmark_signals.py --corpus results/benchmarks_marcos/expC \\
        --corpus results/benchmarks_marcos/expC_G01 \\
        --test-baselines results/benchmarks_marcos/expC_G01/baselines_by_test/runs.csv \\
        --out results/benchmarks_marcos/signals
"""

import argparse
import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier, export_text

from cei_ivae.benchmarks.signals import (data_descriptors, latent_agreement, latent_ci_given_u, mean_pairwise,
                                         modulation_snr, redundancy, skeleton_jaccard)
from cei_ivae.failure_modes.datasets import DatasetSpec, load_dataset
from cei_ivae.failure_modes.store import load_graph

SIGNALS = ["seed_jaccard", "seed_mcc", "seed_span_r2", "edge_ratio", "frac_undirected", "latent_children_mean",
           "elbo_per_var", "active_frac", "max_abs_latent_corr", "latent_dim",
           "redundancy_max", "lambda_min_snr_var", "lambda_min_snr_mean", "zz_ci_reject_rate",
           "n_over_p", "r2_self_max", "r2_self_mean", "log_cond_corr", "nonlin_gap"]
OUTCOMES = ["delta_f1", "span_r2"]


def naive_table(corpus: Path, test_baselines: list) -> pd.DataFrame:
    """Naive PC F1 and edge count per (dataset_name, alpha, indep_test)."""
    b = pd.read_csv(corpus / "evaluation" / "baselines.csv")
    b = b[b.method == "naive"].assign(indep_test="fisherz", name=b.dataset_name)
    parts = [b[["name", "alpha", "indep_test", "proj_f1", "n_est_edges"]]]
    for path in test_baselines:
        t = pd.read_csv(path)
        parts.insert(0, t[t.method == "naive"][["name", "alpha", "indep_test", "proj_f1", "n_est_edges"]])
    nv = pd.concat(parts).drop_duplicates(["name", "alpha", "indep_test"])   # per-test file wins
    return nv.rename(columns={"proj_f1": "naive_f1", "n_est_edges": "naive_edges"})


def corpus_rows(corpus: Path, test_baselines: list, desc_cache: dict) -> pd.DataFrame:
    runs = pd.read_csv(corpus / "evaluation" / "runs.csv")
    runs = runs.merge(naive_table(corpus, test_baselines), left_on=["dataset_name", "alpha", "indep_test"],
                      right_on=["name", "alpha", "indep_test"], how="inner")
    if "u_node" not in runs:                         # corpora from before the u_node axis
        runs["u_node"] = False
    runs["u_node"] = runs.u_node.astype(str).str.lower().eq("true")
    runs["aux_strategy"] = runs.aux_strategy.fillna("none")
    runs["aux_columns"] = runs.aux_columns.fillna("")
    # observed skeletons and latents of every run
    adj = {r.run_id: load_graph(corpus / r.run_dir, observed_only=True).adj for r in runs.itertuples()}
    datasets = {}
    rows = []
    for (did, rule, aux), g_model in runs.groupby(["dataset_id", "latent_strategy", "aux_strategy"]):
        if did not in datasets:
            card = json.loads((corpus / "datasets" / f"{did}.json").read_text())
            datasets[did] = load_dataset(DatasetSpec.from_dict(card["spec"]))
        ds = datasets[did]
        cols = [c for c in str(g_model.aux_columns.iloc[0]).split("+") if c]
        labels = (pd.Series(["|".join(map(str, t)) for t in zip(*[ds.frame[c].astype(str) for c in cols])])
                  .factorize()[0] if cols else None)
        # latents are shared by all (alpha, test, u_node) of a seed: one Z per seed
        Z = {}
        for r in g_model.drop_duplicates("seed").itertuples():
            f = corpus / r.run_dir / "latents.npz"
            if f.exists():
                Z[r.seed] = np.load(f)["Z"]
        agree = [latent_agreement(Z[a], Z[b]) for a, b in itertools.combinations(sorted(Z), 2)]
        seed_mcc = mean_pairwise([x["seed_mcc"] for x in agree])
        seed_span = mean_pairwise([x["seed_span_r2"] for x in agree])
        zsig = pd.DataFrame([{**modulation_snr(z, labels), "zz_ci_reject_rate": latent_ci_given_u(z, labels),
                              **redundancy(z, ds.X.astype(float))} for z in Z.values()]).mean(numeric_only=True)
        if did not in desc_cache:
            cfg = json.loads(str(np.load(ds.spec.ground_truth, allow_pickle=False)["config"]))
            d = data_descriptors(ds.X.astype(float), n_jobs=4)
            desc_cache[did] = dict(bench_id=cfg["benchmark"], graph_id=cfg["graph_id"], p=d["p"],
                                   n_over_p=d["n_over_p"], r2_self_max=d["r2_self_max"],
                                   r2_self_mean=d["r2_self_mean"], log_cond_corr=np.log10(d["cond_corr"]),
                                   nonlin_gap=d["nonlin_gap"],
                                   modulation=(cfg.get("derive") or {}).get("modulation", "-"))
        dd = desc_cache[did]
        for (alpha, test, unode), g in g_model.groupby(["alpha", "indep_test", "u_node"]):
            jac = mean_pairwise([skeleton_jaccard(adj[a], adj[b])
                                 for a, b in itertools.combinations(g.run_id, 2)])
            rows.append(dict(
                dataset_id=did, k_rule="true" if rule.startswith("fixed") else rule, latent_strategy=rule,
                aux=aux, u_node=unode, alpha=alpha, indep_test=test, **dd,
                redundancy_max=zsig.get("redundancy_max", np.nan),
                lambda_min_snr_var=zsig.get("lambda_min_snr_var", np.nan),
                lambda_min_snr_mean=zsig.get("lambda_min_snr_mean", np.nan),
                zz_ci_reject_rate=zsig.get("zz_ci_reject_rate", np.nan),
                delta_f1=float((g.proj_f1 - g.naive_f1).mean()), span_r2=float(g.span_r2.mean()),
                pipe_f1=float(g.proj_f1.mean()), naive_f1=float(g.naive_f1.mean()),
                seed_jaccard=jac, seed_mcc=seed_mcc, seed_span_r2=seed_span,
                edge_ratio=float((g.n_edges_observed / g.naive_edges.clip(lower=1)).mean()),
                frac_undirected=float(g.frac_undirected.mean()),
                latent_children_mean=float(g.latent_children_mean.mean()),
                elbo_per_var=float((g.val_neg_elbo / dd["p"]).mean()),
                active_frac=float((g.active_units / g.latent_dim.clip(lower=1)).mean()),
                max_abs_latent_corr=float(g.max_abs_latent_corr.mean()), latent_dim=float(g.latent_dim.mean())))
    out = pd.DataFrame(rows)
    out["beats"] = (out.delta_f1 > 0).astype(int)
    return out


def correlations(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    scopes = [("pooled", df), *[(b, x) for b, x in df.groupby("bench_id")]]
    if "aux" in df and (df.aux != "none").any():   # u-based signals only mean something when the run has a u
        scopes.append(("runs with a u", df[df.aux != "none"]))
    for scope, g in scopes:
        for s in SIGNALS:
            if g[s].nunique() < 3:
                continue
            row = dict(scope=scope, signal=s, n=len(g))
            for o in OUTCOMES:
                rho, p = spearmanr(g[s], g[o], nan_policy="omit")
                row[f"rho_{o}"], row[f"p_{o}"] = rho, p
            ok = g[[s, "beats"]].dropna()
            row["auc_beats"] = (roc_auc_score(ok.beats, ok[s]) if ok.beats.nunique() == 2 else np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def tree_eval(df: pd.DataFrame, depth: int = 2):
    feats = [s for s in SIGNALS if df[s].notna().mean() >= 0.8]    # signals available for most settings
    d = df.dropna(subset=feats).copy()
    X, y = d[feats].to_numpy(), d.beats.to_numpy()
    groups = (d.bench_id + "_" + d.graph_id.astype(str)).to_numpy()
    res = []
    n_folds = min(5, len(np.unique(groups)))
    if n_folds >= 2 and len(np.unique(y)) == 2:
        pred = np.zeros_like(y)
        for tr, te in GroupKFold(n_splits=n_folds).split(X, y, groups):
            if len(np.unique(y[tr])) < 2:
                pred[te] = y[tr][0]
                continue
            clf = DecisionTreeClassifier(max_depth=depth, class_weight="balanced", random_state=0).fit(X[tr], y[tr])
            pred[te] = clf.predict(X[te])
        res.append(dict(validation=f"GroupKFold by graph ({n_folds} folds)", n=len(y), base_rate_beats=y.mean(),
                        balanced_accuracy=balanced_accuracy_score(y, pred)))
    if len(np.unique(y)) < 2:
        return pd.DataFrame(res), "(only one class: no tree)"
    for train_b, test_b in itertools.permutations(sorted(d.bench_id.unique()), 2):
        tr, te = (d.bench_id == train_b).to_numpy(), (d.bench_id == test_b).to_numpy()
        if len(np.unique(y[tr])) < 2:
            continue
        clf = DecisionTreeClassifier(max_depth=depth, class_weight="balanced", random_state=0).fit(X[tr], y[tr])
        res.append(dict(validation=f"train {train_b} -> test {test_b}", n=int(te.sum()),
                        base_rate_beats=y[te].mean(), balanced_accuracy=balanced_accuracy_score(y[te], clf.predict(X[te]))))
    full = DecisionTreeClassifier(max_depth=depth, class_weight="balanced", random_state=0).fit(X, y)
    return pd.DataFrame(res), export_text(full, feature_names=feats)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", action="append", required=True)
    ap.add_argument("--test-baselines", action="append", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = {}
    df = pd.concat([corpus_rows(Path(c), a.test_baselines, cache) for c in a.corpus], ignore_index=True)
    df.to_csv(out / "settings.csv", index=False)
    corr = correlations(df).round(3)
    corr.to_csv(out / "correlations.csv", index=False)
    trees, text = tree_eval(df)
    trees.round(3).to_csv(out / "tree_validation.csv", index=False)
    (out / "tree_full.txt").write_text(text)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    print(f"{len(df)} settings ({df.groupby('bench_id').size().to_dict()}); "
          f"pipeline beats naive in {df.beats.mean():.1%}")
    print("\n== outcome by setting ==")
    print(df.groupby(["bench_id", "modulation", "indep_test", "aux", "u_node", "k_rule"])
          [["delta_f1", "span_r2", "beats"]].mean().round(3).to_string())
    print("\n== signals: Spearman rho with each outcome, AUC for 'beats' ==")
    print(corr.drop(columns=[c for c in corr if c.startswith("p_")]).to_string(index=False))
    print("\n== depth-2 tree predicting 'beats' ==")
    print(trees.round(3).to_string(index=False))
    print("\ntree fitted on everything:\n" + text)
    print(f"tables -> {out}")


if __name__ == "__main__":
    main()
