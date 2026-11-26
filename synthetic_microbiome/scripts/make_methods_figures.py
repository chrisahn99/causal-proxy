#!/usr/bin/env python
"""Didactic figures for the methods report (synthetic_microbiome/docs/report/methods_for_students.tex).

1. ``methods_scm.png``      true graph of one synthetic dataset (microbes + hidden factors)
                            and the variance modulation of H by the segments u.
2. ``methods_scoring.png``  worked scoring example: the true skeleton vs. the naive-PC and
                            iVAE-pipeline graphs, edges coloured by their category
                            (TP / confounded spurious / other spurious / missed).
Also prints the metric values of the worked example (copied into the report).

Example
-------
    python synthetic_microbiome/scripts/make_methods_figures.py --dataset ofat__baseline__base__r0
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # synthetic_microbiome/ (package smb)

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cei_ivae.causal import CausalConfig, discover  # noqa: E402
from cei_ivae.failure_modes import CorpusStore, DatasetSpec, load_dataset, load_graph  # noqa: E402
from smb.evaluate import Truth, graph_scores, latent_scores  # noqa: E402

C_TP, C_CONF, C_OTHER, C_MISS, C_H = "#2a78d6", "#c0392b", "#e08e0b", "#9aa0a6", "#6a3d9a"


def positions(p, k):
    ang = np.pi / 2 - 2 * np.pi * np.arange(p) / p
    pos = {j: (np.cos(a), np.sin(a)) for j, a in enumerate(ang)}
    hang = np.pi / 2 - 2 * np.pi * (np.arange(k) + 0.5) / k
    pos.update({("H", h): (1.75 * np.cos(a), 1.75 * np.sin(a)) for h, a in enumerate(hang)})
    return pos


def node(ax, xy, label, color, size=0.13):
    ax.add_patch(plt.Circle(xy, size, color=color, zorder=3))
    ax.text(*xy, label, ha="center", va="center", color="white", fontsize=7, zorder=4, fontweight="bold")


def arrow(ax, a, b, color, lw=1.6, ls="-", directed=True, shrink=0.15, alpha=1.0):
    a, b = np.array(a), np.array(b)
    d = (b - a) / np.linalg.norm(b - a)
    a2, b2 = a + shrink * d, b - shrink * d
    ax.annotate("", xy=b2, xytext=a2, zorder=2,
                arrowprops=dict(arrowstyle="-|>" if directed else "-", color=color, lw=lw, ls=ls, alpha=alpha,
                                mutation_scale=10))


def draw_truth(ax, truth):
    p, k = len(truth.names), truth.hidden_map.shape[0]
    pos = positions(p, k)
    for h in range(k):
        for j in np.flatnonzero(truth.hidden_map[h]):
            arrow(ax, pos[("H", h)], pos[j], C_H, lw=0.9, ls="--", alpha=0.6)
    for i, j in zip(*np.nonzero(truth.dag)):
        arrow(ax, pos[i], pos[j], "black")
    for j in range(p):
        node(ax, pos[j], f"X{j + 1}", "#444444")
    for h in range(k):
        node(ax, pos[("H", h)], f"H{h + 1}", C_H, 0.16)
    ax.set_title("True SCM: microbe DAG (black)\nand hidden factors (dashed purple)", fontsize=9)


def draw_scored(ax, truth, est, title):
    p = len(truth.names)
    pos = positions(p, truth.hidden_map.shape[0])
    st = (truth.dag + truth.dag.T) > 0
    se = (est + est.T) > 0
    for i in range(p):
        for j in range(i + 1, p):
            if st[i, j] and se[i, j]:
                if est[i, j] and est[j, i]:
                    arrow(ax, pos[i], pos[j], C_TP, directed=False)
                else:
                    a, b = (i, j) if est[i, j] else (j, i)
                    arrow(ax, pos[a], pos[b], C_TP)
            elif se[i, j]:
                c = C_CONF if truth.confounded[i, j] else C_OTHER
                arrow(ax, pos[i], pos[j], c, directed=False, lw=1.4)
            elif st[i, j]:
                arrow(ax, pos[i], pos[j], C_MISS, directed=False, ls=":", lw=1.4)
    for j in range(p):
        node(ax, pos[j], f"X{j + 1}", "#444444")
    ax.set_title(title, fontsize=9)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--dataset", default="ofat__baseline__base__r0")
    a.add_argument("--corpus", default="synthetic_microbiome/results/failure_ofat")
    a.add_argument("--out", default="synthetic_microbiome/docs/failure_modes")
    args = a.parse_args()

    led = CorpusStore(args.corpus).ledger()
    run = led[(led.dataset_name == args.dataset) & (led.status == "ok") & (led.aux_strategy == "col:age_group+diet")
              & (led.latent_strategy == "fixed:3") & (led.seed == 0) & (led.alpha == 0.01)].iloc[0]
    card = json.loads((Path(args.corpus) / "datasets" / f"{run.dataset_id}.json").read_text())
    spec = DatasetSpec.from_dict(card["spec"])
    ds = load_dataset(spec)
    truth = Truth(spec.ground_truth).align(ds.observed)
    naive = discover(ds.X, ds.observed, mode="observed", config=CausalConfig(alpha=0.01)).feature_graph.adj
    oracle = discover(ds.X, ds.observed, truth.H, ["H1", "H2", "H3"], mode="augmented",
                      config=CausalConfig(alpha=0.01)).feature_graph.adj
    g_full = load_graph(Path(args.corpus) / run.run_dir)
    ivae = g_full.subgraph(ds.observed).adj
    Z = np.load(Path(args.corpus) / run.run_dir / "latents.npz")["Z"]
    lat = json.loads((Path(args.corpus) / run.run_dir / "meta.json").read_text())["resolved"]["latent_names"]

    # ---- figure 1: SCM + variance modulation
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw=dict(width_ratios=[1, 1.15]))
    draw_truth(axs[0], truth)
    axs[0].set_xlim(-2.05, 2.05); axs[0].set_ylim(-2.05, 2.05); axs[0].set_aspect("equal"); axs[0].axis("off")
    seg = truth.segment
    H = truth.H[:, 0]
    order = sorted(np.unique(seg))
    axs[1].boxplot([H[seg == s] for s in order], showfliers=False, widths=0.6,
                   medianprops=dict(color=C_H), boxprops=dict(color="#444444"))
    axs[1].set_xticks(range(1, len(order) + 1), [f"s{s + 1}" for s in order], fontsize=7)
    axs[1].set_xlabel("segment s = (age group, diet)  --  10 segments")
    axs[1].set_ylabel("$H_1$")
    axs[1].set_title("Distribution of $H_1$ in each segment: the auxiliary variable u\n"
                     "shifts its mean and scales its variance (iVAE assumption)", fontsize=9)
    axs[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(Path(args.out) / "methods_scm.png", dpi=170)

    # ---- figure 2: scoring example
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.4))
    for ax, est, t in zip(axs, (naive, ivae, oracle),
                          ("Naive PC on X", "Pipeline: PC on [X, $\\hat z$]", "Oracle: PC on [X, H]")):
        draw_scored(ax, truth, est, t)
        ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.2, 1.3); ax.set_aspect("equal"); ax.axis("off")
    handles = [plt.Line2D([], [], color=c, lw=2, ls=ls) for c, ls in
               ((C_TP, "-"), (C_CONF, "-"), (C_OTHER, "-"), (C_MISS, ":"))]
    fig.legend(handles, ["true positive (arrow = orientation found)", "spurious, confounded pair",
                         "spurious, other pair", "missed true edge"], loc="lower center", ncol=4, fontsize=8,
               frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(Path(args.out) / "methods_scoring.png", dpi=170)

    # ---- metric values of the worked example
    print(f"dataset {args.dataset}: p={len(ds.observed)}, true edges={int(truth.dag.sum())}, "
          f"confounded pairs={int(truth.confounded.sum() // 2)}")
    keys = ["n_est_edges", "tp", "spurious_confounded", "spurious_other", "missed", "skel_precision",
            "skel_recall", "skel_f1", "frac_confounded_pairs_linked", "orient_correct", "orient_reversed",
            "orient_undirected", "orient_acc", "shd"]
    for name, est in (("naive", naive), ("ivae", ivae), ("oracle", oracle)):
        s = graph_scores(truth, est)
        print(name, {k: (round(s[k], 3) if isinstance(s[k], float) else s[k]) for k in keys})
    ls = latent_scores(truth, Z, g_full.adj, lat, g_full.names)
    print("latents", {k: round(v, 3) for k, v in ls.items()})
    from cei_ivae.metrics import correlation_matrix
    print("|corr(H, z)|:\n", correlation_matrix(truth.H, Z).round(3))


if __name__ == "__main__":
    main()
