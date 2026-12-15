#!/usr/bin/env python
"""Figures of the RQ2 report (docs/rq2/rq2_findings.html). Reads the tables written by
scripts/rq2_analysis.py and the sweep results; writes PNGs next to this file.

    python docs/rq2/make_figures.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
TAB = Path("results/proxy/rq2_analysis")
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = {"xproj": "#2a78d6", "pca": "#eb6834", "ivae": "#1baf7a"}   # fixed categorical order
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200})


def fig_t1():
    curve = pd.read_csv(TAB / "t1_noisy_curve.csv")
    m = pd.read_csv(TAB / "t1_matched.csv")
    naive = 0.633
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.grid(True, color=GRID, lw=0.6)
    ax.plot(curve.span_r2, curve.proj_f1, color=INK2, lw=2, marker="o", ms=3.5, zorder=2)
    ax.text(0.86, 0.80, "leak-free proxy\n(noisy oracle)", ha="right", va="center", color=INK2, fontsize=8)
    ax.axhline(naive, color=INK2, lw=1, ls="--", zorder=1)
    ax.text(0.02, naive + 0.008, "naive PC", color=INK2, fontsize=8, va="bottom")
    lpo = {"xproj": "lpo_exact", "pca": "lpo_exact", "ivae": "lpo_blocks"}
    names = {"xproj": "xproj", "pca": "PCA", "ivae": "iVAE"}
    for kind, col in SERIES.items():
        a = m[(m.kind == kind) & (m.encoder == "insample")].iloc[0]
        b = m[(m.kind == kind) & (m.encoder == lpo[kind])].iloc[0]
        ax.annotate("", xy=(b.span_r2, b.proj_f1), xytext=(a.span_r2, a.proj_f1),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.3, shrinkA=5, shrinkB=5))
        ax.scatter(a.span_r2, a.proj_f1, s=46, facecolor="#fcfcfb", edgecolor=col, lw=2, zorder=4)
        ax.scatter(b.span_r2, b.proj_f1, s=46, color=col, edgecolor="#fcfcfb", lw=1.5, zorder=4)
        ax.text(a.span_r2 + 0.015, a.proj_f1, f"{names[kind]} in-sample", color=INK, fontsize=8, va="center")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=6, mfc="#fcfcfb", mec=INK2, mew=1.8, label="in-sample"),
                       Line2D([], [], ls="", marker="o", ms=6, color=INK2, label="leave-pair-out")],
              loc="lower right", frameon=False, fontsize=8)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0.25, 0.9)
    ax.set_xlabel("proxy quality: span R² = R²(H | ẑ)")
    ax.set_ylabel("skeleton F1 (latent projection)")
    fig.tight_layout()
    fig.savefig(HERE / "fig_t1_matched_r2.png")
    plt.close(fig)


def fig_t2():
    g = pd.read_csv(TAB / "t2_gain_proj_f1.csv").set_index("label")
    N = [1000, 5000, 20000]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.grid(True, color=GRID, lw=0.6)
    ax.axhline(0, color=INK2, lw=1, ls="--")
    ax.text(1150, -0.004, "naive PC", color=INK2, fontsize=8, va="top")
    refs = [("oracle|", "oracle", "-", 2.0), ("noisy_oracle|r2=0.95", "leak-free R² 0.95", (0, (5, 2)), 1.5),
            ("noisy_oracle|r2=0.8", "leak-free R² 0.8", (0, (5, 2)), 1.5),
            ("noisy_oracle|r2=0.5", "leak-free R² 0.5", (0, (1, 1.5)), 1.5)]
    for key, lab, ls, lw in refs:
        y = g.loc[key, [str(n) for n in N]].values
        ax.plot(N, y, color=INK2, ls=ls, lw=lw, marker="o", ms=3)
        # R² 0.8 and 0.5 end close together just above naive PC: spread their labels above the dashed line
        dy = {"noisy_oracle|r2=0.8": 0.015, "noisy_oracle|r2=0.5": 0.006}.get(key, 0)
        ax.text(20000 * 1.08, y[-1] + dy, lab, color=INK2, fontsize=8, va="center")
    for key, lab, col in [("xproj|insample", "xproj in-sample", SERIES["xproj"]),
                          ("xproj|lpo_exact", "xproj leave-pair-out", SERIES["xproj"]),
                          ("pca|lpo_exact", "PCA leave-pair-out", SERIES["pca"])]:
        y = g.loc[key, [str(n) for n in N]].values
        ls = ":" if "insample" in key else "-"
        ax.plot(N, y, color=col, lw=2, ls=ls, marker="o", ms=4.5, mec="#fcfcfb", mew=1)
        dy = {"xproj|lpo_exact": -0.012, "pca|lpo_exact": 0.010}.get(key, 0)
        ax.text(20000 * 1.08, y[-1] + dy, lab, color=INK, fontsize=8, va="center")
    ax.set_xscale("log")
    ax.set_xticks(N)
    ax.set_xticklabels(["1 000", "5 000", "20 000"])
    ax.minorticks_off()
    ax.set_xlim(800, 20000 * 3.6)
    ax.set_xlabel("sample size N")
    ax.set_ylabel("F1 gain over naive PC")
    fig.tight_layout()
    fig.savefig(HERE / "fig_t2_gain_vs_n.png")
    plt.close(fig)


def _gain(path):
    d = pd.read_csv(path)
    d = d[d.learner == "pc_always"] if "learner" in d else d
    base = d[d.kind == "none"].set_index("dataset_id").proj_f1
    d = d[d.kind != "none"].copy()
    d["gain"] = d.proj_f1.values - base.loc[d.dataset_id].values
    return d


def fig_t3():
    d = _gain("results/proxy/rq2_t3_pervasiveness/runs.csv")
    d = d[d.mechanism == "linear"]
    iv = _gain("results/proxy/rq2_t3b_pervasiveness_ivae/runs.csv")
    series = [(("oracle", None), "oracle", INK2, "-", 2.0),
              (("noisy_oracle", None), "leak-free R² 0.9", INK2, (0, (5, 2)), 1.5),
              (("xproj", "insample"), "xproj in-sample", SERIES["xproj"], ":", 2.0),
              (("xproj", "lpo_exact"), "xproj leave-pair-out", SERIES["xproj"], "-", 2.0),
              (("pca", "lpo_exact"), "PCA leave-pair-out", SERIES["pca"], "-", 2.0)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    for ax, q in zip(axes, (1, 3)):
        ax.grid(True, color=GRID, lw=0.6)
        ax.axhline(0, color=INK2, lw=1, ls="--")
        s = d[d.n_hidden == q]
        for (kind, enc), lab, col, ls, lw in series:
            x = s[(s.kind == kind) & ((s.encoder == enc) if enc else True)]
            y = x.groupby("hidden_children").gain.mean()
            ax.plot(y.index, y.values, color=col, ls=ls, lw=lw, marker="o", ms=3.5,
                    mec="#fcfcfb" if col != INK2 else col, mew=0.8, label=lab)
        if q == 3:
            y = iv[(iv.kind == "ivae") & (iv.encoder == "lpo_blocks")].groupby("hidden_children").gain.mean()
            ax.plot(y.index, y.values, color=SERIES["ivae"], lw=2, marker="o", ms=4, mec="#fcfcfb",
                    label="iVAE leave-pair-out (K = 5)")
        ax.set_title(f"{q} hidden confounder" + ("s" if q > 1 else ""), fontsize=9, color=INK)
        ax.set_xlabel("children per confounder (of 30 variables)")
        ax.set_xticks([2, 4, 8, 15, 30])
    axes[0].set_ylabel("F1 gain over naive PC (linear worlds)")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(HERE / "fig_t3_pervasiveness.png")
    plt.close(fig)


def fig_t5():
    import numpy as np
    from scipy.stats import norm
    s = pd.read_csv("results/proxy/rq2_t5_population/summary.csv")
    s = s[s.d == 30]
    fig, ax = plt.subplots(figsize=(6.2, 3.7))
    ax.grid(True, color=GRID, lw=0.6)
    zc = norm.ppf(1 - 0.01 / 2)
    for N in (1000, 5000, 20000):
        thr = np.tanh(zc / np.sqrt(N - 6))
        ax.axhline(thr, color=INK2, lw=0.9, ls=(0, (2, 2)))
        ax.text(31.5, thr * 1.04, f"detectable at N = {N:,}".replace(",", " "), color=INK2, fontsize=7.5,
                va="bottom")
    series = [("noisy r2=0.8", "leak-free R² 0.8", INK2, (0, (5, 2))),
              ("noisy r2=0.95", "leak-free R² 0.95", INK2, (0, (1, 1.5))),
              ("xproj|insample", "xproj in-sample", SERIES["xproj"], ":"),
              ("xproj|lpo", "xproj leave-pair-out", SERIES["xproj"], "-"),
              ("xproj|lno", "xproj leave-neighbourhood-out", SERIES["xproj"], (0, (6, 2))),
              ("pca|lpo", "PCA leave-pair-out", SERIES["pca"], "-")]
    for key, lab, col, ls in series:
        y = s[s.proxy == key].set_index("c").rho_conf_median
        ax.plot(y.index, y.values, color=col, ls=ls, lw=1.8, marker="o", ms=3.5,
                mec="#fcfcfb" if col != INK2 else col, mew=0.8, label=lab)
    ax.set_yscale("log")
    ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5])
    ax.set_yticklabels(["0.02", "0.05", "0.1", "0.2", "0.5"])
    ax.minorticks_off()
    ax.set_ylim(0.015, 0.7)
    ax.set_xticks([2, 5, 8, 12, 20, 30])
    ax.set_xlim(1, 44)
    ax.set_xlabel("children per confounder (d = 30)")
    ax.set_ylabel("median |partial corr.| left\nin confounded pairs (exact)")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", frameon=False, fontsize=7.5, ncol=3,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(HERE / "fig_t5_residual.png")
    plt.close(fig)


def fig_gcm():
    """MLP worlds of T0/T1: leak-free curve under Fisher-z and GCM, oracle, and the learned proxies under GCM."""
    vs = pd.read_csv(TAB / "gcm_t1_vs_fisherz.csv")
    m = pd.read_csv(TAB / "gcm_t1_matched.csv")
    t0 = pd.read_csv(TAB / "gcm_t0_vs_fisherz.csv", header=[0, 1], index_col=[0, 1])
    f1 = t0["proj_f1"]
    naive = {"fisherz": f1.loc[("none", "insample"), "fisherz"], "gcm": f1.loc[("none", "insample"), "gcm"]}
    oracle = {"fisherz": f1.loc[("oracle", "insample"), "fisherz"], "gcm": f1.loc[("oracle", "insample"), "gcm"]}
    tone = {"fisherz": "#a3a29d", "gcm": INK}
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.grid(True, color=GRID, lw=0.6)
    for t, lab in (("fisherz", "Fisher-z"), ("gcm", "GCM")):
        xs = list(vs.r2_target) + [1.0]
        ys = list(vs[t]) + [oracle[t]]
        ax.plot(xs, ys, color=tone[t], lw=2, marker="o", ms=3.5, zorder=2)
        ax.axhline(naive[t], color=tone[t], lw=1, ls="--", zorder=1)
        if t == "gcm":
            ax.text(1.0, oracle[t] + 0.012, f"oracle, {lab}", ha="right", va="bottom", color=tone[t], fontsize=8)
        else:   # below the curve, with a leader line, so the label does not sit on the grey curve
            ax.annotate(f"oracle, {lab}", xy=(1.0, oracle[t]), xytext=(1.0, 0.555), ha="right", va="center",
                        color=tone[t], fontsize=8,
                        arrowprops=dict(arrowstyle="-", color=tone[t], lw=0.8, shrinkA=2, shrinkB=4))
    ax.text(0.02, naive["gcm"] + 0.006, "naive PC, GCM", color=INK, fontsize=8, va="bottom")
    ax.text(0.02, naive["fisherz"] - 0.006, "naive PC, Fisher-z", color=tone["fisherz"], fontsize=8, va="top")
    ax.text(0.62, 0.745, "leak-free proxy\n(noisy oracle)", ha="right", va="center", color=INK2, fontsize=8)
    lpo = {"xproj": "lpo_exact", "pca": "lpo_exact", "ivae": "lpo_blocks"}
    names = {"xproj": "xproj", "pca": "PCA", "ivae": "iVAE"}
    for kind, col in SERIES.items():
        a = m[(m.kind == kind) & (m.encoder == "insample")].iloc[0]
        b = m[(m.kind == kind) & (m.encoder == lpo[kind])].iloc[0]
        ax.annotate("", xy=(b.span_r2, b.proj_f1), xytext=(a.span_r2, a.proj_f1),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.3, shrinkA=5, shrinkB=5))
        ax.scatter(a.span_r2, a.proj_f1, s=46, facecolor="#fcfcfb", edgecolor=col, lw=2, zorder=4)
        ax.scatter(b.span_r2, b.proj_f1, s=46, color=col, edgecolor="#fcfcfb", lw=1.5, zorder=4)
        ax.text(a.span_r2 + 0.015, a.proj_f1, f"{names[kind]} in-sample", color=INK, fontsize=8, va="center")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=tone["fisherz"], lw=2, label="Fisher-z"),
                       Line2D([], [], color=tone["gcm"], lw=2, label="GCM"),
                       Line2D([], [], ls="", marker="o", ms=6, mfc="#fcfcfb", mec=INK2, mew=1.8,
                              label="in-sample (GCM)"),
                       Line2D([], [], ls="", marker="o", ms=6, color=INK2, label="leave-pair-out (GCM)")],
              loc="lower right", frameon=False, fontsize=8)
    ax.set_xlim(0, 1.03)
    ax.set_ylim(0.25, 0.97)
    ax.set_xlabel("proxy quality: span R² = R²(H | ẑ)")
    ax.set_ylabel("skeleton F1 (latent projection)")
    fig.tight_layout()
    fig.savefig(HERE / "fig_gcm_mlp.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_t1()
    fig_t2()
    fig_t3()
    fig_t5()
    fig_gcm()
    print("figures written to", HERE)
