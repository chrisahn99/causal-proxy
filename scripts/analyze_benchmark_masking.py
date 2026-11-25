#!/usr/bin/env python
"""Analysis of experiment C (pipeline on root-masked benchmark datasets) after
``scripts/evaluate_synthetic.py --out <corpus>``.

Tables (printed and written to ``<corpus>/evaluation/analysis/``):

1. ``methods.csv``  mean scores per masking level, alpha and method: naive PC, FCI, oracles (PC on [H, X],
   on [H + noise, X] with corr 0.95, on the best linear function of X for H) and the pipeline (VAE, u = none,
   k = number of masked nodes or chosen by ELBO). Pipeline runs are averaged over seeds within a dataset first.
2. ``paired.csv``   pipeline vs naive on the same dataset: mean difference, win rate (pipeline strictly
   better), Wilcoxon signed-rank p-value; for skeleton F1 and for the share of confounded pairs linked.
3. ``by_proxy.csv`` the same comparison split by how well the masked nodes can be recovered linearly from
   the observed ones (R^2(H | X) >= 0.9: an observed "twin" of the masked node exists) and by whether the
   masking is informative (naive PC links at least one confounded pair).

Every method is labelled with its CI test (``[fisherz]``, ``[rcit]``) and the pipeline is always paired with
naive PC using the same test. The reference methods of ``evaluate_synthetic.py`` use Fisher-z only;
``--test-baselines <runs.csv>`` (written by ``run_benchmark_baselines.py --tests fisherz rcit``) adds naive PC and
the oracle for other tests.

The truth is used here only for scoring. Datasets from the same graph are not independent: counts of
distinct graphs are reported next to counts of datasets.

Example
-------
    python scripts/analyze_benchmark_masking.py --corpus results/benchmarks_marcos/expC
    python scripts/analyze_benchmark_masking.py --corpus results/benchmarks_marcos/expC_G01 \\
        --test-baselines results/benchmarks_marcos/expC_G01/baselines_by_test/runs.csv
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from cei_ivae.failure_modes.datasets import DatasetSpec, load_dataset
from cei_ivae.synthetic.evaluate import Truth, _r2

METRICS = ["proj_f1", "proj_precision", "proj_recall", "frac_confounded_pairs_linked", "n_est_edges"]
BASE_METHODS = {"naive": "naive PC", "fci": "FCI", "oracle_tiers": "oracle PC on [H, X]",
                "oracle_r0.95": "oracle, H + noise (r = 0.95)", "oracle_xproj": "oracle, best linear f(X) for H"}
TEST_BASE_METHODS = {"naive": "naive PC", "oracle": "oracle PC on [H, X]",   # run_benchmark_baselines.py names
                     "naive_u": "naive PC + u node", "oracle_u": "oracle PC on [H, X] + u node"}


def dataset_descriptors(corpus: Path, dataset_ids) -> pd.DataFrame:
    rows = []
    for did in dataset_ids:
        card = json.loads((corpus / "datasets" / f"{did}.json").read_text())
        spec = DatasetSpec.from_dict(card["spec"])
        ds = load_dataset(spec)
        t = Truth(spec.ground_truth).align(ds.observed)
        cfg = json.loads(str(np.load(spec.ground_truth, allow_pickle=False)["config"]))
        rows.append(dict(dataset_id=did, bench_id=cfg["benchmark"], graph_id=cfg["graph_id"],
                         mask_k=t.H.shape[1], r2_h_given_x_min=float(_r2(t.H, ds.X.astype(float)).min()),
                         modulation=(cfg.get("derive") or {}).get("modulation", "-")))
    return pd.DataFrame(rows)


def paired(df: pd.DataFrame, a: str, b: str, metric: str, better: str) -> dict:
    d = (df[a] - df[b]).dropna()
    if better == "lower":
        d = -d
    p = wilcoxon(d).pvalue if len(d) >= 6 and (d != 0).any() else np.nan
    return dict(metric=metric, n_datasets=len(d), mean_diff=d.mean() if better == "higher" else -d.mean(),
                win_rate=float((d > 0).mean()), loss_rate=float((d < 0).mean()), wilcoxon_p=p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--test-baselines", default=None, help="runs.csv of run_benchmark_baselines.py")
    ap.add_argument("--proxy-threshold", type=float, default=0.9)
    ap.add_argument("--k-label", choices=["rule", "value"], default="rule",
                    help="'rule': fixed:K -> 'true' (k = number of masked nodes); 'value': keep fixed:K")
    ap.add_argument("--by", default=None, help="extra dataset grouping from the truth config, e.g. 'modulation'")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    corpus = Path(a.corpus)
    ev = corpus / "evaluation"
    out = ev / "analysis"
    out.mkdir(exist_ok=True)
    runs = pd.read_csv(ev / "runs.csv")
    base = pd.read_csv(ev / "baselines.csv")
    desc = dataset_descriptors(corpus, sorted(runs.dataset_id.unique()))

    # pipeline: mean over seeds within (dataset, k rule, test, alpha)
    if "u_node" not in runs:
        runs["u_node"] = False
    unode = runs.u_node.astype(str).str.lower().eq("true")
    aux = runs.aux_strategy.fillna("none").str.replace("col:", "", regex=False)
    u_label = np.where(aux == "none", "", "u=" + aux + np.where(unode, "+node", "") + " ")
    k_label = (runs.latent_strategy.str.replace("fixed:\\d+", "true", regex=True) if a.k_label == "rule"
               else runs.latent_strategy)
    runs["method"] = "pipeline " + u_label + "k=" + k_label + " [" + runs.indep_test + "]"
    pipe = (runs.groupby(["dataset_id", "method", "alpha"])
            [METRICS + ["mcc", "span_r2", "latent_dim"]].mean().reset_index())
    b = base[base.method.isin(BASE_METHODS)].copy()
    b["method"] = b.method.map(BASE_METHODS) + " [fisherz]"
    parts = [b[["dataset_id", "method", "alpha"] + METRICS]]
    if a.test_baselines:
        tb = pd.read_csv(a.test_baselines)
        tb = tb[tb.method.isin(TEST_BASE_METHODS)].copy()
        tb["method"] = tb.method.map(TEST_BASE_METHODS) + " [" + tb.indep_test + "]"
        name_to_id = dict(zip(runs.dataset_name, runs.dataset_id))
        tb["dataset_id"] = tb.name.map(name_to_id)
        tb = tb.dropna(subset=["dataset_id"])
        parts = [p[~p.method.isin(tb.method.unique())] for p in parts]   # one source per (method, test)
        parts.append(tb[["dataset_id", "method", "alpha"] + METRICS])
    allm = pd.concat(parts + [pipe], ignore_index=True)
    allm = allm.merge(desc, on="dataset_id")

    # 1. method table
    order = sorted(set(allm.method) - set(pipe.method)) + sorted(pipe.method.unique())
    keys = ["mask_k"] + ([a.by] if a.by else []) + ["alpha", "method"]
    t1 = (allm.groupby(keys)
          .agg(n_datasets=("dataset_id", "nunique"), n_graphs=("graph_id", "nunique"),
               **{m: (m, "mean") for m in METRICS + ["mcc", "span_r2", "latent_dim"]})
          .reset_index())
    t1["method"] = pd.Categorical(t1.method, order)
    t1 = t1.sort_values(keys).round(3)
    t1.to_csv(out / "methods.csv", index=False)

    # 2. paired pipeline vs naive
    by = a.by or "mask_k"
    wide = allm.pivot_table(index=["dataset_id", by, "alpha"], columns="method", values=METRICS).reset_index()
    def naive_of(pm):                                   # naive PC with the same CI test as the pipeline
        return "naive PC [" + pm.rsplit("[", 1)[1]

    rows = []
    for pm in sorted(pipe.method.unique()):
        if naive_of(pm) not in set(allm.method):
            print(f"no '{naive_of(pm)}' baseline: {pm} is not paired (pass --test-baselines)")
            continue
        for (grp, alpha), w in wide.groupby([by, "alpha"]):
            for metric, better in (("proj_f1", "higher"), ("frac_confounded_pairs_linked", "lower")):
                df = pd.DataFrame({"p": w[(metric, pm)], "n": w[(metric, naive_of(pm))]})
                rows.append(dict(pipeline=pm, **{by: grp}, alpha=alpha, **paired(df, "p", "n", metric, better)))
    t2 = pd.DataFrame(rows).round(4)
    t2.to_csv(out / "paired.csv", index=False)

    # 3. split by proxy availability and informativeness
    rows = []
    for pm in sorted(pipe.method.unique()):
        if naive_of(pm) not in set(allm.method):
            continue
        naive = allm[allm.method == naive_of(pm)][["dataset_id", "alpha", "frac_confounded_pairs_linked", "proj_f1"]]
        pp = allm[allm.method == pm][["dataset_id", "alpha", "proj_f1", "frac_confounded_pairs_linked",
                                      "r2_h_given_x_min", "graph_id"]]
        m = pp.merge(naive, on=["dataset_id", "alpha"], suffixes=("_pipe", "_naive"))
        m["twin"] = np.where(m.r2_h_given_x_min >= a.proxy_threshold, "H recoverable from X (twin)", "no twin")
        m["informative"] = np.where(m.frac_confounded_pairs_linked_naive > 0, "naive links confounded pairs",
                                    "naive links none")
        for (alpha, tw, inf), g in m.groupby(["alpha", "twin", "informative"]):
            d = g.proj_f1_pipe - g.proj_f1_naive
            rows.append(dict(pipeline=pm, alpha=alpha, twin=tw, informative=inf, n_datasets=len(g),
                             n_graphs=g.graph_id.nunique(), f1_naive=g.proj_f1_naive.mean(),
                             f1_pipeline=g.proj_f1_pipe.mean(), mean_diff=d.mean(), win_rate=(d > 0).mean(),
                             conf_linked_naive=g.frac_confounded_pairs_linked_naive.mean(),
                             conf_linked_pipe=g.frac_confounded_pairs_linked_pipe.mean()))
    t3 = pd.DataFrame(rows).round(3)
    t3.to_csv(out / "by_proxy.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("== 1. methods (means over datasets) ==\n", t1.to_string(index=False))
    print("\n== 2. pipeline vs naive, paired by dataset ==\n", t2.to_string(index=False))
    print("\n== 3. split by twin / informative masking ==\n", t3.to_string(index=False))
    print(f"\ndatasets with an observed twin of a masked node (R2(H|X) >= {a.proxy_threshold}): "
          f"{(desc.r2_h_given_x_min >= a.proxy_threshold).sum()}/{len(desc)}")
    print(f"tables -> {out}")


if __name__ == "__main__":
    main()
