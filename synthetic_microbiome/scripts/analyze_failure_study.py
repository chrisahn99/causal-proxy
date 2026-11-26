#!/usr/bin/env python
"""Analyse an evaluated synthetic failure-mode study (figures + summary tables).

Inputs: the ``evaluation/`` folders written by ``scripts/evaluate_corpus.py`` for
the OFAT corpus and (optionally) the random-design corpus, plus the ``design.csv``
of ``scripts/make_failure_corpus.py``.

Outputs (``--figs``): PNG figures and CSV tables used by
``docs/FAILURE_MODES_SYNTHETIC.md``.

Example
-------
    python synthetic_microbiome/scripts/analyze_failure_study.py --ofat synthetic_microbiome/results/failure_ofat --random synthetic_microbiome/results/failure_random \
        --design synthetic_microbiome/data/failure_corpus/design.csv --figs synthetic_microbiome/docs/failure_modes
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # synthetic_microbiome/ (package smb)

import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

warnings.filterwarnings("ignore")

# reference palette (light mode), categorical slots in fixed order + neutrals
C = dict(s1="#2a78d6", s2="#eb6834", s3="#1baf7a", s4="#eda100", s5="#e87ba4", s7="#6250d6",
         ink="#0b0b0b", ink2="#52514e", muted="#8a8984", grid="#e6e5e1", surface="#fcfcfb")
plt.rcParams.update({
    "figure.facecolor": C["surface"], "axes.facecolor": C["surface"], "savefig.facecolor": C["surface"],
    "axes.edgecolor": C["muted"], "axes.labelcolor": C["ink2"], "xtick.color": C["ink2"], "ytick.color": C["ink2"],
    "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "lines.linewidth": 2, "lines.markersize": 5, "legend.frameon": False,
})

# pipeline configurations shown as "methods" (aux strategy, latent strategy)
METHODS = {
    "iVAE, oracle u, k=3": ("col:age_group+diet", "fixed:3"),
    "iVAE, data-driven (top1:hetero, elbo k)": ("top1:hetero", "elbo:1-6"),
    "VAE, no u, k=3": ("none", "fixed:3"),
}
STYLE = {
    "naive PC on X": dict(color=C["ink2"], ls="-", marker="o"),
    "oracle PC on [X,H]": dict(color=C["ink"], ls="--", marker="s"),
    "iVAE, oracle u, k=3": dict(color=C["s1"], ls="-", marker="o"),
    "iVAE, data-driven (top1:hetero, elbo k)": dict(color=C["s2"], ls="-", marker="^"),
    "VAE, no u, k=3": dict(color=C["s3"], ls="-", marker="D"),
}
LEVEL_ORDER = {
    "n_samples": ["300", "1000", "base", "10000"], "n_microbes": ["6", "base", "20", "40"],
    "noise_std": ["0.1", "base", "0.8", "1.5"], "expected_degree": ["0.5", "base", "2.0", "3.0"],
    "hidden_strength": ["0.25", "0.5", "base", "2.0"], "n_hidden": ["1", "2", "base", "5"],
    "hidden_children": ["2", "3", "base", "8"],
    "aux_informativeness": ["none", "weak", "medium", "base", "strong"],
    "n_segments": ["2", "4", "base", "20"], "mechanism": ["base", "nonlinear"],
    "hidden_mechanism": ["base", "nonlinear"], "noise_dist": ["base", "laplace", "student3"],
    "output": ["base", "compositional"],
}
BASE_LABEL = {"n_samples": "3000", "n_microbes": "10", "noise_std": "0.3", "expected_degree": "1.0",
              "hidden_strength": "1.0", "n_hidden": "3", "hidden_children": "5", "aux_informativeness": "base",
              "n_segments": "10", "mechanism": "linear", "hidden_mechanism": "linear", "noise_dist": "gaussian",
              "output": "continuous"}
SIGNALS = {
    "uz_own_hetero": "u-z variance modulation (own u)",
    "uz_own_eta2_mean": "u-z eta^2 (own u)",
    "uz_all_hetero": "u-z variance modulation (all candidates)",
    "uz_all_eta2_mean": "u-z eta^2 (all candidates)",
    "seed_stability": "skeleton stability across seeds (Jaccard)",
    "val_neg_elbo_per_var": "held-out -ELBO / p",
    "active_frac": "active units / k",
    "max_abs_latent_corr": "max |corr| between latents",
    "edges_removed_vs_naive": "fraction of naive edges removed",
    "density": "observed edges / p",
    "frac_undirected": "fraction undirected edges",
    "latent_children_mean": "observed children per latent",
    "latent_dim": "k (resolved)",
    "desc_n_over_p": "n / p",
    "desc_mean_abs_corr": "mean |corr(X)|",
    "desc_corr_condition_number": "condition number of corr(X)",
    "desc_mean_abs_skew": "mean |skew(X)|",
    "desc_mean_excess_kurtosis": "mean excess kurtosis(X)",
}


def load(root, design):
    runs = pd.read_csv(Path(root) / "evaluation" / "runs.csv")
    base = pd.read_csv(Path(root) / "evaluation" / "baselines.csv")
    d = design.rename(columns={"name": "dataset_name"})
    keep = ["dataset_name", "family", "factor", "level", "n_segments", "n_confounded_pairs"]
    runs = runs.merge(d[keep].rename(columns={"n_segments": "true_n_segments", "n_confounded_pairs": "design_conf_pairs"}),
                      on="dataset_name", how="left")
    base = base.merge(d[["dataset_name", "factor", "level"]], on="dataset_name", how="left")
    # signals that need cross-run information (still no ground truth)
    naive_edges = base[base.method == "naive"].set_index(["dataset_name", "alpha"]).n_est_edges
    key = list(zip(runs.dataset_name, runs.alpha))
    ne = naive_edges.reindex(key).to_numpy()
    runs["edges_removed_vs_naive"] = 1 - runs.n_edges_observed / np.where(ne > 0, ne, np.nan)
    runs["density"] = runs.n_edges_observed / runs.n_observed
    runs["active_frac"] = runs.active_units / runs.latent_dim
    runs["val_neg_elbo_per_var"] = runs.val_neg_elbo / runs.n_observed
    runs["seed_stability"] = seed_stability(runs, root)
    nf1 = base[base.method == "naive"].set_index(["dataset_name", "alpha"]).skel_f1.reindex(key).to_numpy()
    of1 = base[base.method == "oracle"].set_index(["dataset_name", "alpha"]).skel_f1.reindex(key).to_numpy()
    runs["naive_f1"], runs["oracle_f1"] = nf1, of1
    runs["delta_f1_vs_naive"] = runs.skel_f1 - nf1
    return runs, base


def seed_stability(runs, root):
    """Jaccard similarity of the observed skeleton between the replicate seeds of a configuration."""
    from cei_ivae.failure_modes import load_graph
    skel = {}
    for i, r in runs.iterrows():
        g = load_graph(Path(root) / r.run_dir, observed_only=True)
        A = ((g.adj + g.adj.T) > 0)
        skel[i] = set(zip(*np.nonzero(np.triu(A, 1))))
    out = pd.Series(np.nan, index=runs.index)
    for _, grp in runs.groupby(["dataset_name", "aux_strategy", "latent_strategy", "alpha"]):
        idx = list(grp.index)
        if len(idx) < 2:
            continue
        for i in idx:
            sims = []
            for j in idx:
                if i != j:
                    u = skel[i] | skel[j]
                    sims.append(len(skel[i] & skel[j]) / len(u) if u else 1.0)
            out[i] = np.mean(sims)
    return out


def method_rows(runs, base, alpha):
    """Long table: dataset x method -> metrics (averaged over pipeline seeds)."""
    out = []
    for name, (aux, lat) in METHODS.items():
        r = runs[(runs.aux_strategy == aux) & (runs.latent_strategy == lat) & (runs.alpha == alpha)]
        g = r.groupby(["dataset_name", "factor", "level"], as_index=False).mean(numeric_only=True)
        g["method"] = name
        out.append(g)
    for m, label in (("naive", "naive PC on X"), ("oracle", "oracle PC on [X,H]")):
        b = base[(base.method == m) & (base.alpha == alpha)].copy()
        b["method"] = label
        out.append(b)
    return pd.concat(out, ignore_index=True)


def ofat_frame(long):
    """Attach the baseline datasets to every factor as level 'base'."""
    base_rows = long[long.factor == "baseline"]
    parts = [long[long.factor != "baseline"]]
    for f in LEVEL_ORDER:
        b = base_rows.copy()
        b["factor"], b["level"] = f, "base"
        parts.append(b)
    return pd.concat(parts, ignore_index=True)


def plot_ofat(long, metric, ylabel, path, ylim=None):
    facs = list(LEVEL_ORDER)
    ncol = 5
    nrow = int(np.ceil(len(facs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 2.5 * nrow), sharey=True)
    for ax, f in zip(axes.flat, facs):
        sub = long[long.factor == f]
        levels = LEVEL_ORDER[f]
        for m, st in STYLE.items():
            s = sub[sub.method == m]
            if s.empty or metric not in s:
                continue
            g = s.groupby("level")[metric].agg(["mean", "sem"]).reindex(levels)
            x = np.arange(len(levels))
            ax.errorbar(x, g["mean"], yerr=g["sem"], label=m, capsize=0, elinewidth=1, **st)
        ax.set_xticks(np.arange(len(levels)))
        ax.set_xticklabels([BASE_LABEL[f] + "*" if l == "base" else l for l in levels], fontsize=8)
        ax.set_title(f.replace("_", " "))
        if ylim:
            ax.set_ylim(*ylim)
    for ax in axes.flat[len(facs):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower right", bbox_to_anchor=(0.98, 0.04), fontsize=9)
    fig.suptitle(f"{ylabel} by data-generating factor (* = baseline; mean ± s.e. over DAGs)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def ofat_table(long, metrics):
    t = long.groupby(["factor", "level", "method"])[metrics].mean().round(3).reset_index()
    return t


def choices_table(runs):
    """Effect of each pipeline choice across the OFAT corpus (paired against naive PC)."""
    g = runs.groupby(["aux_strategy", "latent_strategy", "alpha"])
    t = g.agg(skel_f1=("skel_f1", "mean"), delta_f1_vs_naive=("delta_f1_vs_naive", "mean"),
              win_rate=("delta_f1_vs_naive", lambda s: (s > 0).mean()),
              loss_rate=("delta_f1_vs_naive", lambda s: (s < 0).mean()),
              precision=("skel_precision", "mean"), recall=("skel_recall", "mean"),
              spurious_conf=("spurious_confounded", "mean"), spurious_other=("spurious_other", "mean"),
              missed=("missed", "mean"), mcc=("mcc", "mean"), span_r2=("span_r2", "mean"), k=("latent_dim", "mean"),
              stability=("seed_stability", "mean")).round(3).reset_index()
    return t.sort_values("delta_f1_vs_naive", ascending=False)


def proxy_noise_figure(runs, base, path):
    """Spurious confounded edges: iVAE (z = g(X,u)) vs noisy oracle H + noise of the same quality."""
    b = base[base.method.str.startswith("oracle")].copy()
    b["r"] = b.method.map(lambda m: 1.0 if m == "oracle" else float(m.split("_r")[1]))
    r = runs[runs.latent_strategy == "fixed:3"].copy()
    r = r[r.factor.isin(["baseline", "n_samples", "noise_std", "hidden_strength", "hidden_children",
                         "expected_degree", "n_microbes"])]
    bb = b[b.dataset_name.isin(r.dataset_name.unique())]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, metric, lab in ((axes[0], "frac_confounded_pairs_linked", "confounded pairs left linked (fraction)"),
                            (axes[1], "skel_recall", "skeleton recall")):
        g = bb.groupby("r")[metric].agg(["mean", "sem"])
        ax.errorbar(g.index, g["mean"], yerr=g["sem"], color=C["ink"], ls="--", marker="s",
                    label="PC on [X, H + independent noise]")
        for aux, col, lbl in (("col:age_group+diet", C["s1"], "PC on [X, iVAE z] (oracle u)"),
                              ("none", C["s3"], "PC on [X, VAE z] (no u)")):
            s = r[r.aux_strategy == aux]
            ax.scatter(s.span_r, s[metric], s=10, alpha=0.35, color=col, label=lbl, edgecolors="none")
            bins = pd.cut(s.span_r, [0.5, 0.8, 0.9, 0.95, 0.97, 0.99, 1.0])
            gm = s.groupby(bins)[[metric, "span_r"]].mean().dropna()
            ax.plot(gm.span_r, gm[metric], color=col, lw=2)
        ax.set_xlabel("proxy quality: sqrt(R^2 of H on z)  /  corr(H+noise, H)")
        ax.set_ylabel(lab)
        ax.set_xlim(0.6, 1.005)
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Is the gap to the oracle explained by proxy noise alone?", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def signals_table(runs, target):
    rows = []
    for s, lab in SIGNALS.items():
        if s not in runs:
            continue
        v = runs[[s, target]].dropna()
        if len(v) < 20 or v[s].nunique() < 3:
            continue
        rho, p = spearmanr(v[s], v[target])
        # within-dataset correlation (does the signal rank configurations of the SAME dataset?)
        w = []
        for _, g in runs.groupby("dataset_name"):
            g = g[[s, target]].dropna()
            if len(g) >= 6 and g[s].nunique() > 2 and g[target].nunique() > 1:
                w.append(spearmanr(g[s], g[target])[0])
        rows.append(dict(signal=s, description=lab, spearman=rho, p_value=p, n=len(v),
                         within_dataset_spearman=np.nanmean(w) if w else np.nan))
    return pd.DataFrame(rows).sort_values("spearman", key=np.abs, ascending=False).round(3)


def decision_tree(runs, target_col, label, path_png, depth=3):
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.tree import DecisionTreeClassifier, plot_tree
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    feats = [s for s in SIGNALS if s in runs]
    d = runs[feats + [target_col, "dataset_name"]].dropna(subset=[target_col]).copy()
    d[feats] = d[feats].fillna(d[feats].median())
    y = d[target_col].astype(int).to_numpy()
    clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=40, class_weight="balanced", random_state=0)
    proba = cross_val_predict(clf, d[feats], y, groups=d.dataset_name, cv=GroupKFold(5), method="predict_proba")[:, 1]
    res = dict(target=label, n=len(y), positive_rate=float(y.mean()),
               cv_auc=float(roc_auc_score(y, proba)), cv_balanced_acc=float(balanced_accuracy_score(y, proba > 0.5)))
    clf.fit(d[feats], y)
    fig, ax = plt.subplots(figsize=(13, 5.5))
    plot_tree(clf, feature_names=feats, class_names=["risky", "reliable"], filled=False, impurity=False,
              proportion=True, rounded=True, fontsize=7, ax=ax)
    ax.set_title(f"Decision tree on no-ground-truth signals - target: {label} "
                 f"(grouped 5-fold CV AUC {res['cv_auc']:.2f})", loc="left")
    fig.tight_layout()
    fig.savefig(path_png, dpi=130)
    plt.close(fig)
    imp = pd.Series(clf.feature_importances_, index=feats).sort_values(ascending=False)
    res["top_features"] = ", ".join(f"{k} ({v:.2f})" for k, v in imp.head(5).items() if v > 0)
    return res


def plot_signal_scatter(runs, path):
    """The deck's first hypothesis: does u-z dependence go with a good graph?"""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    cols = {"none": C["s3"], "all": C["s7"], "top1:hetero": C["s2"], "bottom1:hetero": C["s5"],
            "col:age_group+diet": C["s1"]}
    for ax, (x, xl) in zip(axes, (("uz_all_hetero", "u-z variance modulation of z (all candidates)"),
                                  ("mcc", "MCC(z, H)  [needs truth]"),
                                  ("seed_stability", "skeleton stability across seeds"))):
        for aux, col in cols.items():
            s = runs[runs.aux_strategy == aux]
            if s.empty:
                continue
            ax.scatter(s[x], s.skel_f1, s=8, alpha=0.35, color=col, label=aux, edgecolors="none")
        ax.set_xlabel(xl)
        ax.set_ylabel("skeleton F1")
    axes[0].legend(fontsize=7, markerscale=2, title="aux strategy", title_fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_proxy_curve(csv, path):
    """Required proxy quality vs n (from scripts/proxy_quality_curve.py)."""
    d = pd.read_csv(csv)
    strengths = sorted(d.hidden_strength.unique())
    ns = sorted(d.n.unique())
    cols = [C["s3"], C["s1"], C["s7"], C["s2"], C["s5"]]
    fig, axes = plt.subplots(2, len(strengths), figsize=(4 * len(strengths), 6.2), sharey="row")
    for j, hs in enumerate(strengths):
        for i, (metric, lab) in enumerate((("frac_confounded_pairs_linked", "confounded pairs left linked"),
                                           ("skel_f1", "skeleton F1"))):
            ax = axes[i, j]
            for n, col in zip(ns, cols):
                g = d[(d.hidden_strength == hs) & (d.n == n)].groupby("r")[metric].mean()
                x = -np.log10(1 - np.minimum(g.index.to_numpy(), 0.9999))
                ax.plot(x, g.to_numpy(), color=col, marker="o", label=f"n = {n}")
            ticks = [0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.0]
            ax.set_xticks(-np.log10(1 - np.minimum(ticks, 0.9999)))
            ax.set_xticklabels(["0.8", "0.9", ".95", ".98", ".99", ".995", ".999", "1"], fontsize=8)
            if i == 0:
                ax.set_title(f"confounding strength x{hs}")
            if i == 1:
                ax.set_xlabel("proxy quality corr(H + noise, H)  (log scale towards 1)")
            if j == 0:
                ax.set_ylabel(lab)
    axes[0, -1].legend(fontsize=8)
    fig.suptitle("How good must the confounder proxy be? PC on [X, H + independent noise], baseline regime, 10 graphs",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_ksweep(root, design, path_png, path_csv):
    """Latent-dimension misspecification: graph quality vs forced k, by true number of hidden factors."""
    runs = pd.read_csv(Path(root) / "evaluation" / "runs.csv")
    base = pd.read_csv(Path(root) / "evaluation" / "baselines.csv")
    d = design.rename(columns={"name": "dataset_name"})[["dataset_name", "n_hidden"]]
    runs, base = runs.merge(d, on="dataset_name"), base.merge(d, on="dataset_name")
    t = runs.groupby(["aux_strategy", "n_hidden", "latent_dim"])[
        ["skel_f1", "skel_recall", "frac_confounded_pairs_linked", "span_r2", "mcc"]].mean().round(3)
    t.to_csv(path_csv)
    hs = sorted(runs.n_hidden.unique())
    cols = [C["s3"], C["s1"], C["s7"], C["s2"]]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
    for ax, (metric, lab) in zip(axes, (("skel_f1", "skeleton F1"), ("skel_recall", "skeleton recall"),
                                        ("frac_confounded_pairs_linked", "confounded pairs left linked"))):
        for h, col in zip(hs, cols):
            g = runs[(runs.n_hidden == h) & (runs.aux_strategy == "col:age_group+diet")].groupby("latent_dim")[metric].mean()
            ax.plot(g.index, g.to_numpy(), color=col, marker="o", label=f"true #H = {h}")
            nv = base[(base.n_hidden == h) & (base.method == "naive")][metric].mean()
            ax.axhline(nv, color=col, ls=":", lw=1.2)
            ax.plot([h], [g.get(h, np.nan)], marker="o", ms=10, mfc="none", mec=col, mew=1.5)
        ax.set_xlabel("latent dimension k given to the iVAE")
        ax.set_ylabel(lab)
    axes[0].legend(fontsize=8)
    fig.suptitle("Latent-dimension misspecification (iVAE, oracle u; dotted = naive PC; circle = true k)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path_png, dpi=130)
    plt.close(fig)


def plot_presets(presets_root, ofat_runs, figs):
    """Graph / latent quality by iVAE hyper-parameter preset (oracle u, k = 3, alpha = 0.01, seed 0)."""
    pr = pd.read_csv(Path(presets_root) / "evaluation" / "runs.csv")
    base = ofat_runs[(ofat_runs.aux_strategy == "col:age_group+diet") & (ofat_runs.latent_strategy == "fixed:3")
                     & (ofat_runs.alpha == 0.01) & (ofat_runs.seed == 0)]
    keep = ["dataset_name", "ivae_preset", "skel_f1", "skel_precision", "skel_recall", "frac_confounded_pairs_linked",
            "mcc", "span_r2", "val_neg_elbo", "orient_acc", "footprint_f1"]
    d = pd.concat([pr[[c for c in keep if c in pr]], base[[c for c in keep if c in base]]], ignore_index=True)
    lin = ~d.dataset_name.str.contains("mechanism|output")
    t = d[lin].groupby("ivae_preset")[keep[2:]].mean().round(3)
    t["n_datasets"] = d[lin].groupby("ivae_preset").size()
    t.sort_values("span_r2").to_csv(figs / "presets_table.csv")
    order = t.sort_values("span_r2").index.tolist()
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=False)
    for ax, (m, lab) in zip(axes, (("span_r2", "subspace R^2"), ("mcc", "MCC"), ("frac_confounded_pairs_linked",
                                    "confounded pairs linked"), ("skel_f1", "skeleton F1"))):
        g = d[lin].groupby("ivae_preset")[m].agg(["mean", "sem"]).reindex(order)
        ax.barh(np.arange(len(order)), g["mean"], xerr=g["sem"], color=C["s1"], height=0.6)
        ax.set_yticks(np.arange(len(order)))
        ax.set_yticklabels(order if ax is axes[0] else [])
        ax.set_title(lab)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Does a different / bigger iVAE help? (oracle u, k = 3, 93 linear-regime datasets)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(figs / "presets.png", dpi=130)
    plt.close(fig)


def plot_alpha_sweep(csv, figs):
    d = pd.read_csv(csv)
    d["family"] = d.dataset_name.str.extract(r"ofat__(.+?)__")[0]
    d.groupby(["method", "alpha"])[["skel_f1", "skel_precision", "skel_recall", "frac_confounded_pairs_linked"]] \
        .mean().round(3).to_csv(figs / "alpha_sweep_table.csv")
    labels = {"naive": "naive PC on X", "oracle": "oracle PC on [X,H]", "latents:col:age_group+diet": "iVAE, oracle u, k=3",
              "latents:none": "VAE, no u, k=3"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (m, lab) in zip(axes, (("skel_f1", "skeleton F1"), ("skel_recall", "skeleton recall"),
                                   ("frac_confounded_pairs_linked", "confounded pairs left linked"))):
        for meth, l in labels.items():
            g = d[d.method == meth].groupby("alpha")[m].agg(["mean", "sem"])
            ax.errorbar(g.index, g["mean"], yerr=g["sem"], label=l, elinewidth=1, **STYLE[l])
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xlabel("PC significance level alpha (stricter ->)")
        ax.set_ylabel(lab)
    axes[0].legend(fontsize=8)
    fig.suptitle("Stricter tests vs residual confounding (Fisher-z, saved latents, linear regimes, 8 DAGs per regime)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(figs / "alpha_sweep.png", dpi=130)
    plt.close(fig)
    # by sample size
    sub = d[d.family.isin(["n_samples", "baseline"])].copy()
    sub["n"] = sub["n"].astype(int)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True)
    for ax, n in zip(axes, sorted(sub.n.unique())):
        for meth, l in labels.items():
            g = sub[(sub.method == meth) & (sub.n == n)].groupby("alpha").skel_f1.mean()
            ax.plot(g.index, g.to_numpy(), label=l, **STYLE[l])
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_title(f"n = {n}")
        ax.set_xlabel("alpha")
    axes[0].set_ylabel("skeleton F1")
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figs / "alpha_sweep_by_n.png", dpi=130)
    plt.close(fig)


def plot_rcit(csv, figs):
    d = pd.read_csv(csv)
    t = d.groupby(["regime", "test", "method"]).agg(
        skel_f1=("skel_f1", "mean"), sem=("skel_f1", "sem"), recall=("skel_recall", "mean"),
        precision=("skel_precision", "mean"), conf_linked=("frac_confounded_pairs_linked", "mean"),
        n_dags=("skel_f1", "size")).round(3)
    t.to_csv(figs / "nonparametric_ci_table.csv")
    regimes = list(dict.fromkeys(d.regime))
    fig, axes = plt.subplots(1, len(regimes), figsize=(3.3 * len(regimes), 3.3), sharey=True)
    cols = {"naive": C["ink2"], "ivae": C["s1"], "oracle": C["ink"]}
    for ax, reg in zip(np.atleast_1d(axes), regimes):
        for i, test in enumerate(("fisherz", "rcit")):
            for j, m in enumerate(("naive", "ivae", "oracle")):
                v = d[(d.regime == reg) & (d.test == test) & (d.method == m)].skel_f1
                ax.bar(i * 4 + j, v.mean(), yerr=v.sem(), color=cols[m], alpha=1.0 if test == "rcit" else 0.45,
                       label=m if (i == 1 and reg == regimes[0]) else None)
        ax.set_xticks([1, 5])
        ax.set_xticklabels(["Fisher-z", "RCIT"])
        ax.set_title(reg.replace("__", " = "), fontsize=9)
        ax.grid(axis="x", visible=False)
    np.atleast_1d(axes)[0].set_ylabel("skeleton F1")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.suptitle("Linear (Fisher-z) vs non-parametric (RCIT) CI test, 8 DAGs per regime", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(figs / "rcit.png", dpi=130)
    plt.close(fig)


def plot_headline(runs, base, figs, rruns=None, rbase=None):
    """One-glance summary: graph metrics of naive / pipeline / noisy oracle / oracle (linear OFAT regimes, alpha 0.01)."""
    lin = ["baseline", "n_samples", "noise_std", "hidden_strength", "hidden_children", "expected_degree",
           "n_microbes", "n_hidden", "aux_informativeness", "n_segments", "noise_dist"]
    r = runs[(runs.alpha == 0.01) & runs.factor.isin(lin) & (runs.latent_strategy == "fixed:3")]
    b = base[(base.alpha == 0.01) & base.dataset_name.isin(r.dataset_name.unique())]
    rows = {
        "naive PC on X": b[b.method == "naive"],
        "VAE latents (no u)": r[r.aux_strategy == "none"],
        "iVAE latents (oracle u)": r[r.aux_strategy == "col:age_group+diet"],
        "H + noise, corr 0.99": b[b.method == "oracle_r0.99"],
        "oracle: true H": b[b.method == "oracle"],
    }
    metrics = [("skel_f1", "skeleton F1"), ("skel_precision", "precision"), ("skel_recall", "recall"),
               ("frac_confounded_pairs_linked", "confounded pairs\nleft linked (lower = better)")]
    cols = [C["ink2"], C["s3"], C["s1"], C["s4"], C["ink"]]
    fig, axes = plt.subplots(1, len(metrics) + (1 if rruns is not None else 0), figsize=(14, 3.4))
    for ax, (m, lab) in zip(axes, metrics):
        vals = [rows[k][m].mean() for k in rows]
        errs = [rows[k][m].sem() for k in rows]
        ax.bar(np.arange(len(rows)), vals, yerr=errs, color=cols, width=0.7)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8, color=C["ink2"])
        ax.set_xticks([])
        ax.set_title(lab)
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
    if rruns is not None:
        ax = axes[-1]
        rr = rruns[rruns.alpha == 0.01]
        rb = rbase[rbase.alpha == 0.01]
        vals = [rb[rb.method == "naive"].skel_f1.mean(), rr[rr.aux_strategy == "none"].skel_f1.mean(),
                rr[rr.aux_strategy == "col:age_group+diet"].skel_f1.mean(),
                rb[rb.method == "oracle_r0.99"].skel_f1.mean(), rb[rb.method == "oracle"].skel_f1.mean()]
        ax.bar(np.arange(5), vals, color=cols, width=0.7)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8, color=C["ink2"])
        ax.set_xticks([])
        ax.set_ylim(0, 1)
        ax.set_title("skeleton F1\n100 random regimes (k by ELBO)")
        ax.grid(axis="x", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in cols]
    fig.legend(handles, list(rows), loc="lower center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Headline: latents remove ~half of the confounded links but also ~1/3 of the true edges -> F1 stays at the naive level",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(figs / "headline.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ofat", required=True)
    p.add_argument("--random", default=None)
    p.add_argument("--design", required=True)
    p.add_argument("--figs", default="synthetic_microbiome/docs/failure_modes")
    p.add_argument("--alpha", type=float, default=0.01, help="alpha of the OFAT figures")
    p.add_argument("--ksweep", default=None, help="evaluated k-sweep corpus (optional)")
    p.add_argument("--reps", default=None, help="evaluated extra-replicate corpus (optional)")
    p.add_argument("--presets", default=None, help="evaluated iVAE-preset corpus (optional)")
    a = p.parse_args()
    figs = Path(a.figs)
    figs.mkdir(parents=True, exist_ok=True)
    if (figs / "proxy_quality_curve.csv").exists():
        plot_proxy_curve(figs / "proxy_quality_curve.csv", figs / "proxy_quality_curve.png")
    design = pd.read_csv(a.design)

    if a.ksweep and (Path(a.ksweep) / "evaluation" / "runs.csv").exists():
        plot_ksweep(a.ksweep, design, figs / "ksweep.png", figs / "ksweep_table.csv")
    runs, base = load(a.ofat, design)
    runs.to_csv(figs / "ofat_runs_enriched.csv.gz", index=False)
    if a.presets and (Path(a.presets) / "evaluation" / "runs.csv").exists():
        plot_presets(a.presets, runs, figs)
    if (figs / "alpha_sweep.csv").exists():
        plot_alpha_sweep(figs / "alpha_sweep.csv", figs)
    if (figs / "nonparametric_ci.csv").exists():
        plot_rcit(figs / "nonparametric_ci.csv", figs)
    pool_runs, pool_base = runs, base
    if a.reps and (Path(a.reps) / "evaluation" / "runs.csv").exists():
        rr, rb = load(a.reps, design)
        rr.to_csv(figs / "reps_runs_enriched.csv.gz", index=False)
        pool_runs, pool_base = pd.concat([runs, rr], ignore_index=True), pd.concat([base, rb], ignore_index=True)
    long = ofat_frame(method_rows(pool_runs, pool_base, a.alpha))
    metrics = ["skel_f1", "skel_precision", "skel_recall", "shd_norm", "spurious_confounded", "spurious_other",
               "frac_confounded_pairs_linked", "missed", "orient_acc", "mcc", "mcc_spearman", "span_r2", "h_coverage", "footprint_f1", "latent_dim"]
    ofat_table(long, [m for m in metrics if m in long]).to_csv(figs / "ofat_table.csv", index=False)
    plot_ofat(long, "skel_f1", "skeleton F1", figs / "ofat_f1.png", ylim=(0, 1.02))
    plot_ofat(long, "frac_confounded_pairs_linked", "confounded pairs left linked", figs / "ofat_confounded.png",
              ylim=(-0.02, 1.02))
    plot_ofat(long, "skel_recall", "skeleton recall", figs / "ofat_recall.png", ylim=(0, 1.02))
    plot_ofat(long[long.method.str.contains("VAE")], "mcc", "MCC(z, H)", figs / "ofat_mcc.png", ylim=(0.4, 1.01))
    plot_ofat(long[long.method.str.contains("VAE")], "span_r2", "R^2 of H on z (subspace)", figs / "ofat_span_r2.png",
              ylim=(0.4, 1.01))
    plot_ofat(long, "orient_acc", "orientation accuracy (recovered true edges)", figs / "ofat_orient.png",
              ylim=(-0.02, 1.02))
    choices_table(runs).to_csv(figs / "pipeline_choices.csv", index=False)
    proxy_noise_figure(runs, base, figs / "proxy_noise.png")
    plot_signal_scatter(runs, figs / "signals_scatter_ofat.png")
    base.groupby(["method", "alpha"])[["skel_f1", "skel_recall", "skel_precision", "frac_confounded_pairs_linked"]] \
        .mean().round(3).to_csv(figs / "baselines_summary.csv")

    all_runs = [runs.assign(corpus="ofat")]
    if a.random:
        rr, rb = load(a.random, design)
        rr.to_csv(figs / "random_runs_enriched.csv.gz", index=False)
        all_runs.append(rr.assign(corpus="random"))
        choices_table(rr).to_csv(figs / "pipeline_choices_random.csv", index=False)
        rb.groupby(["method", "alpha"])[["skel_f1", "skel_recall", "skel_precision"]].mean().round(3) \
            .to_csv(figs / "baselines_summary_random.csv")
        plot_signal_scatter(rr, figs / "signals_scatter_random.png")
    plot_headline(runs, base, figs, *( (rr, rb) if a.random else (None, None)))
    allr = pd.concat(all_runs, ignore_index=True)
    allr["good"] = (allr.skel_f1 >= 0.7).astype(int)
    allr["beats_naive"] = (allr.delta_f1_vs_naive > 0).astype(int)
    for target in ("skel_f1", "delta_f1_vs_naive"):
        signals_table(allr, target).to_csv(figs / f"signals_vs_{target}.csv", index=False)
    trees = [decision_tree(allr, "good", "skeleton F1 >= 0.7", figs / "tree_good.png"),
             decision_tree(allr, "beats_naive", "beats naive PC", figs / "tree_beats_naive.png")]
    # out-of-domain check: train on OFAT, test on random
    if a.random:
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.metrics import roc_auc_score
        feats = [s for s in SIGNALS if s in allr]
        tr, te = allr[allr.corpus == "ofat"].copy(), allr[allr.corpus == "random"].copy()
        med = tr[feats].median()
        for tgt in ("good", "beats_naive"):
            clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=40, class_weight="balanced", random_state=0)
            clf.fit(tr[feats].fillna(med), tr[tgt])
            if te[tgt].nunique() > 1:
                trees.append(dict(target=f"{tgt} (train OFAT -> test random)", n=len(te),
                                  positive_rate=float(te[tgt].mean()),
                                  cv_auc=float(roc_auc_score(te[tgt], clf.predict_proba(te[feats].fillna(med))[:, 1]))))
    pd.DataFrame(trees).round(3).to_csv(figs / "decision_trees.csv", index=False)
    print(f"figures and tables -> {figs}")


if __name__ == "__main__":
    main()
