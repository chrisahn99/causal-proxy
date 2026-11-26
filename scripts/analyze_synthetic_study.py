#!/usr/bin/env python
"""Tables and figures of the generic synthetic failure-mode study.

Inputs: evaluated corpora (scripts/evaluate_synthetic.py) and the design table of
scripts/make_synthetic_study.py. Outputs go to ``--figs`` (default docs/synthetic_study).

    python scripts/analyze_synthetic_study.py --ofat results/synth_ofat --random results/synth_random \
        --design data/synthetic_study/design.csv
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr, wilcoxon  # noqa: E402

from make_synthetic_study import OFAT  # noqa: E402

PIPE = ("col:env", "fixed:3")                  # the reference pipeline configuration
COLORS = {"naive": "#9aa0a6", "fci": "#c9b18a", "pipeline (u = env)": "#2a78d6", "pipeline (no u)": "#8fbfef",
          "oracle_tiers": "#2a2a2a", "oracle_always": "#6a3d9a", "oracle_r0.99": "#b39ddb", "oracle_r0.95": "#d1c4e9",
          "oracle_xproj": "#e08e0b"}
LABELS = {"naive": "naive PC on X", "fci": "FCI on X", "oracle_tiers": "PC on [H, X] (pipeline design)",
          "oracle_always": "PC always conditioning on H", "oracle_r0.99": "PC on [H + noise (r=0.99), X]",
          "oracle": "PC on [H, X], no tiers",
          "oracle_r0.95": "PC on [H + noise (r=0.95), X]",
          "oracle_xproj": "PC on [best linear f(X) for H, X]"}
G = ["proj_f1", "proj_precision", "proj_recall", "frac_confounded_pairs_linked", "mag_f1", "dag_f1",
     "proj_orient_acc"]
L = ["mcc", "mcc_spearman", "span_r2", "z_from_h_r2", "footprint_f1"]


def load(root, design):
    runs = pd.read_csv(Path(root) / "evaluation" / "runs.csv")
    base = pd.read_csv(Path(root) / "evaluation" / "baselines.csv")
    d = design.rename(columns={"name": "dataset_name"})
    keep = ["dataset_name", "family", "factor", "level", "seed", "r2_h_given_x", "n_proj_edges",
            "n_confounded_only", "n_mediated_edges", "masking", "mechanism", "n_samples", "n_observed", "n_hidden",
            "hidden_strength", "noise_frac", "env_strength", "env_target", "n_envs", "expected_degree", "graph",
            "noise", "heteroscedastic", "hidden_children", "frac_hidden_with_parents"]
    d = d[[c for c in keep if c in d]].rename(columns={"seed": "data_seed"})
    runs = runs.merge(d, on="dataset_name", how="left", suffixes=("", "_design"))
    base = base.merge(d, on="dataset_name", how="left")
    return runs, base


def method_table(runs, base):
    """One row per (dataset, method) for the pipeline configurations and the baselines."""
    sel = lambda a, k: runs[(runs.aux_strategy == a) & (runs.latent_strategy == k)]  # noqa: E731
    parts = [base]
    for lab, (a, k) in {"pipeline (u = env)": PIPE, "pipeline (no u)": ("none", "fixed:3"),
                        "pipeline (u = env, k by ELBO)": ("col:env", "elbo:1-6")}.items():
        g = sel(a, k).groupby("dataset_name")[G + L].mean().reset_index()
        g["method"] = lab
        parts.append(g)
    t = pd.concat(parts, ignore_index=True)
    meta = runs.drop_duplicates("dataset_name").set_index("dataset_name")
    for c in ("factor", "level", "family", "masking", "mechanism", "r2_h_given_x"):
        if c in meta:
            t[c] = t.dataset_name.map(meta[c])
    return t


def level_order(factor):
    base = {"n_samples": "3000", "n_observed": "15", "n_hidden": "3", "hidden_children": "4",
            "expected_degree": "2.0", "graph": "er", "masking": "confounder", "mechanism": "linear",
            "noise": "gaussian", "noise_frac": "0.5", "heteroscedastic": "no", "hidden_strength": "1.0",
            "n_envs": "10", "env_strength": "medium", "env_target": "hidden"}[factor]
    levels = list(OFAT[factor]) + [base]
    try:
        return sorted(levels, key=float), base
    except ValueError:
        return [base] + list(OFAT[factor]), base


def ofat_long(t):
    """Expand the baseline rows into every factor (baseline = the factor's default level)."""
    rows = []
    for factor in OFAT:
        _, base_level = level_order(factor)
        f = t[t.factor == factor].copy()
        b = t[t.factor == "baseline"].copy()
        b["factor"], b["level"] = factor, base_level
        rows += [f, b]
    return pd.concat(rows, ignore_index=True)


def ofat_figure(lt, metric, methods, path, title, ylim=(0, 1)):
    factors = list(OFAT)
    nc = 5
    nr = int(np.ceil(len(factors) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.6 * nr), squeeze=False)
    for ax, factor in zip(axs.flat, factors):
        order, base = level_order(factor)
        d = lt[lt.factor == factor]
        x = np.arange(len(order))
        for m in methods:
            g = d[d.method == m].groupby("level")[metric]
            mu = g.mean().reindex(order)
            se = (g.std() / np.sqrt(g.count())).reindex(order)
            ax.errorbar(x, mu, yerr=se, marker="o", ms=3.5, lw=1.4, capsize=2, color=COLORS.get(m, "#444"),
                        label=LABELS.get(m, m))
        ax.set_xticks(x, [f"{o}*" if o == base else o for o in order], fontsize=7, rotation=30)
        ax.set_title(factor, fontsize=9)
        ax.set_ylim(*ylim)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axs.flat[len(factors):]:
        ax.axis("off")
    h, lab = axs.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=min(len(lab), 7), fontsize=8, frameon=False)
    fig.suptitle(title + "   (* = baseline level; mean ± s.e. over replicate graphs)", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fidelity_figure(t, path):
    """Skeleton F1 against how well the latent block recovers H.

    Independent-noise proxies H + e sit at R2 = r^2; the best linear function of X sits at R2(H | X);
    the pipeline's posterior mean sits at its span_r2 = R2(H | Z)."""
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    w = t.pivot_table(index="dataset_name", columns="method", values="proj_f1")
    r2 = t.drop_duplicates("dataset_name").set_index("dataset_name").r2_h_given_x.reindex(w.index)
    sp = t[t.method == "pipeline (u = env)"].set_index("dataset_name").span_r2.reindex(w.index)
    ax = axs[0]
    ax.scatter(r2, w["oracle_xproj"], s=10, color=COLORS["oracle_xproj"], alpha=0.6,
               label=LABELS["oracle_xproj"] + "  (x = R2(H | X))")
    ax.scatter(sp, w["pipeline (u = env)"], s=10, color=COLORS["pipeline (u = env)"], alpha=0.6,
               label="pipeline (u = env)  (x = R2(H | Z))")
    xs = [0.81, 0.9025, 0.9801, 1.0]
    ys = [w[m].mean() for m in ("oracle_r0.9", "oracle_r0.95", "oracle_r0.99", "oracle_tiers")]
    ax.plot(xs, ys, "-o", color="#6a3d9a", ms=4, label="H + independent noise (mean)")
    ax.axhline(w["naive"].mean(), color=COLORS["naive"], ls="--", lw=1, label="naive PC (mean)")
    ax.set_xlabel("R2 of H recovered from the latent block")
    ax.set_ylabel("skeleton F1 (latent projection)")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7.5, loc="lower left", frameon=False)
    ax.set_title("One point per OFAT dataset", fontsize=9)
    ax = axs[1]
    bins = pd.cut(r2, [0, 0.4, 0.6, 0.8, 1.0])
    for m, lab in (("naive", "naive PC"), ("oracle_xproj", LABELS["oracle_xproj"]), ("oracle_tiers", "PC on [H, X]")):
        g = w[m].groupby(bins, observed=True)
        mu, se = g.mean(), g.std() / np.sqrt(g.count())
        ax.errorbar(np.arange(len(mu)), mu, yerr=se, marker="o", ms=4, capsize=2, color=COLORS.get(m), label=lab)
    ax.set_xticks(np.arange(4), ["<0.4", "0.4-0.6", "0.6-0.8", ">0.8"])
    ax.set_xlabel("R2(H | X): how much of H is recoverable from X at all")
    ax.legend(fontsize=7.5, frameon=False)
    ax.set_title("Binned by recoverability", fontsize=9)
    for ax in axs:
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def paired(t, a, b, metric):
    w = t.pivot_table(index="dataset_name", columns="method", values=metric)[[a, b]].dropna()
    d = w[a] - w[b]
    return float(d.mean()), (float(wilcoxon(d).pvalue) if (d != 0).any() else 1.0), float((d > 0).mean()), len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ofat", default="results/synth_ofat")
    ap.add_argument("--random", default="results/synth_random")
    ap.add_argument("--design", default="data/synthetic_study/design.csv")
    ap.add_argument("--figs", default="docs/synthetic_study")
    a = ap.parse_args()
    out = Path(a.figs)
    out.mkdir(parents=True, exist_ok=True)
    design = pd.read_csv(a.design)
    runs, base = load(a.ofat, design)
    t = method_table(runs, base)
    t.to_csv(out / "ofat_methods.csv.gz", index=False)
    runs.to_csv(out / "ofat_runs.csv.gz", index=False)

    methods = ["naive", "fci", "pipeline (u = env)", "pipeline (no u)", "pipeline (u = env, k by ELBO)",
               "oracle_xproj", "oracle_r0.95", "oracle_r0.99", "oracle_tiers", "oracle", "oracle_always"]
    # ---- headline: baseline regime and all OFAT datasets
    head = []
    for scope, d in (("baseline regime", t[t.factor == "baseline"]), ("all OFAT datasets", t)):
        g = d[d.method.isin(methods)].groupby("method")[G + ["mcc", "span_r2"]].mean().reindex(methods)
        g.insert(0, "scope", scope)
        head.append(g)
    head = pd.concat(head).round(3)
    head.to_csv(out / "headline.csv")
    print(head.to_string())

    tests = []
    for x, y in [("pipeline (u = env)", "naive"), ("pipeline (u = env)", "fci"), ("pipeline (u = env)", "pipeline (no u)"),
                 ("pipeline (u = env, k by ELBO)", "pipeline (u = env)"), ("oracle_always", "oracle_tiers"),
                 ("fci", "naive"), ("oracle_xproj", "naive"), ("oracle_r0.95", "oracle_xproj"),
                 ("pipeline (u = env)", "oracle_xproj")]:
        for m in ("proj_f1", "proj_recall", "frac_confounded_pairs_linked", "mag_f1"):
            md, p, win, n = paired(t, x, y, m)
            tests.append(dict(a=x, b=y, metric=m, mean_diff=round(md, 4), p_wilcoxon=p, frac_a_better=round(win, 3), n=n))
    tests = pd.DataFrame(tests)
    tests.to_csv(out / "tests.csv", index=False)
    print(tests.to_string())

    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    hm = ["naive", "fci", "pipeline (no u)", "pipeline (u = env)", "oracle_xproj", "oracle_r0.95", "oracle_tiers",
          "oracle_always"]
    d = t[t.method.isin(hm)]
    for ax, (m, lab) in zip(axs, (("proj_f1", "skeleton F1 (latent projection)"), ("proj_recall", "recall"),
                                  ("proj_precision", "precision"), ("frac_confounded_pairs_linked",
                                                                    "confounded pairs linked"))):
        g = d.groupby("method")[m]
        mu, se = g.mean().reindex(hm), (g.std() / np.sqrt(g.count())).reindex(hm)
        y = np.arange(len(hm))[::-1]
        ax.barh(y, mu, xerr=1.96 * se, color=[COLORS.get(x, "#444") for x in hm], height=0.65,
                error_kw=dict(lw=0.8, capsize=2))
        for yy, v, e in zip(y, mu, se):
            ax.text(v + 1.96 * e + 0.01, yy, f"{v:.2f}", va="center", fontsize=7)
        ax.set_yticks(y, [LABELS.get(x, x) for x in hm], fontsize=8)
        ax.set_xlim(0, 1.1)
        ax.set_title(lab, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"All {t.dataset_name.nunique()} OFAT datasets (mean, 95% CI)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "headline.png", dpi=160)
    plt.close(fig)

    # ---- fidelity vs usefulness: F1 against R2(H | proxy)
    fidelity_figure(t, out / "fidelity.png")

    # ---- OFAT per factor
    lt = ofat_long(t)
    fm = ["naive", "fci", "pipeline (no u)", "pipeline (u = env)", "oracle_xproj", "oracle_tiers", "oracle_always"]
    ofat_figure(lt, "proj_f1", fm, out / "ofat_f1.png", "Skeleton F1 against the latent projection")
    ofat_figure(lt, "frac_confounded_pairs_linked", fm, out / "ofat_confounded.png", "Confounded pairs left linked")
    ofat_figure(lt, "proj_recall", fm, out / "ofat_recall.png", "Skeleton recall")
    lat = lt[lt.method.isin(["pipeline (u = env)", "pipeline (no u)"])].copy()
    rows = []
    for m in ("mcc", "span_r2"):
        x = lat.copy()
        x["method"] = x.method + f" {m}"
        x["value"] = x[m]
        rows.append(x)
    ceil = lt[lt.method == "naive"].copy()
    ceil["method"], ceil["value"] = "linear R2(H | X) (ceiling for a linear encoder)", ceil["r2_h_given_x"]
    rows.append(ceil)
    lat = pd.concat(rows)
    COLORS.update({"pipeline (u = env) mcc": "#2a78d6", "pipeline (no u) mcc": "#8fbfef",
                   "pipeline (u = env) span_r2": "#e08e0b", "pipeline (no u) span_r2": "#f3c27a",
                   "linear R2(H | X) (ceiling for a linear encoder)": "#2a2a2a"})
    ofat_figure(lat, "value", ["pipeline (u = env) mcc", "pipeline (no u) mcc", "pipeline (u = env) span_r2",
                               "pipeline (no u) span_r2", "linear R2(H | X) (ceiling for a linear encoder)"],
                out / "ofat_latent.png", "Latent recovery: MCC and subspace R2 of the masked nodes")

    # per-factor table
    tab = (lt[lt.method.isin(fm)].groupby(["factor", "level", "method"])[["proj_f1", "proj_recall",
                                                                           "frac_confounded_pairs_linked"]]
           .mean().unstack("method").round(2))
    tab.to_csv(out / "ofat_table.csv")
    lt2 = lt[lt.method == "pipeline (u = env)"].groupby(["factor", "level"])[L].mean().round(3)
    lt2.to_csv(out / "ofat_latent_table.csv")

    # ---- choice of u and k (all runs)
    uk = runs.groupby(["aux_strategy", "latent_strategy"])[G[:4] + L + ["latent_dim"]].mean().round(3)
    uk.to_csv(out / "pipeline_choices.csv")
    print(uk.to_string())

    # ---- random design
    if Path(a.random, "evaluation", "runs.csv").exists():
        rr, rb = load(a.random, design)
        # the random grid uses k by ELBO only: that is the pipeline here
        sel = rr[rr.aux_strategy == "col:env"].groupby("dataset_name")[G + L].mean().reset_index()
        sel["method"] = "pipeline (u = env)"
        sel0 = rr[rr.aux_strategy == "none"].groupby("dataset_name")[G + L].mean().reset_index()
        sel0["method"] = "pipeline (no u)"
        rt = pd.concat([rb, sel, sel0], ignore_index=True)
        rt.to_csv(out / "random_methods.csv.gz", index=False)
        rm = ["naive", "fci", "pipeline (no u)", "pipeline (u = env)", "oracle_xproj", "oracle_tiers", "oracle_always"]
        rs = rt[rt.method.isin(rm)].groupby("method")[G[:5] + ["mcc", "span_r2"]].mean().reindex(rm).round(3)
        rs.to_csv(out / "random_summary.csv")
        print(rs.to_string())
        w = rt.pivot_table(index="dataset_name", columns="method", values="proj_f1")
        dd = design.set_index("name").loc[w.index]
        w["delta_vs_naive"] = w["pipeline (u = env)"] - w["naive"]
        w["delta_vs_fci"] = w["pipeline (u = env)"] - w["fci"]
        print("random: win rate vs naive", round((w.delta_vs_naive > 0).mean(), 3), "vs FCI",
              round((w.delta_vs_fci > 0).mean(), 3))
        facs = ["n_samples", "n_observed", "n_hidden", "hidden_children", "expected_degree", "noise_frac",
                "hidden_strength", "n_envs", "r2_h_given_x", "n_confounded_only", "n_mediated_edges",
                "frac_hidden_with_parents"]
        cor = []
        for f in facs:
            rho, p = spearmanr(dd[f].astype(float), w.delta_vs_naive)
            cor.append(dict(factor=f, rho_delta_vs_naive=round(rho, 3), p=p))
        for f in ("masking", "mechanism", "env_strength", "env_target", "graph", "noise"):
            for lvl, g in w.groupby(dd[f]):
                cor.append(dict(factor=f"{f}={lvl}", mean_delta_vs_naive=round(g.delta_vs_naive.mean(), 3), n=len(g)))
        cor = pd.DataFrame(cor)
        cor.to_csv(out / "random_factors.csv", index=False)
        print(cor.to_string())
        fig, ax = plt.subplots(figsize=(5.2, 5))
        cmap = {m: c for m, c in zip(["confounder", "random", "source", "mediator", "hub"],
                                     ["#2a78d6", "#e08e0b", "#6a3d9a", "#c0392b", "#2a9d8f"])}
        for m, g in w.groupby(dd["masking"]):
            ax.scatter(g["naive"], g["pipeline (u = env)"], s=18, c=cmap[m], label=m, alpha=0.85)
        ax.plot([0, 1], [0, 1], color="#999", lw=0.8)
        ax.set_xlabel("naive PC: skeleton F1")
        ax.set_ylabel("pipeline (u = env): skeleton F1")
        ax.legend(title="masking", fontsize=8)
        ax.set_title("Random design: one point per dataset", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / "random_scatter.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
