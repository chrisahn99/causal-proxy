#!/usr/bin/env python
"""Didactic figures for the methods note of the generic synthetic study.

``masking_examples.png``  one small SCM per masking strategy: the full DAG (hidden nodes in purple)
                          and its latent projection over the observed nodes (directed edges in
                          black, bidirected = hidden confounding in red, edges created by a hidden
                          mediator in blue).
``mechanisms.png``        x_j against its single parent for each mechanism family.

    python scripts/make_synthetic_methods_figures.py --out docs/synthetic_study
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cei_ivae.synthetic import SCMConfig, generate  # noqa: E402

PURPLE, RED, BLUE = "#6a3d9a", "#c0392b", "#2a78d6"


def circle(n, r=1.0, start=np.pi / 2):
    a = start - 2 * np.pi * np.arange(n) / n
    return np.c_[r * np.cos(a), r * np.sin(a)]


def arrow(ax, a, b, color, ls="-", lw=1.3, head=True, both=False, rad=0.0):
    ax.annotate("", xy=b, xytext=a, zorder=2,
                arrowprops=dict(arrowstyle=("<|-|>" if both else "-|>") if head else "-", color=color, lw=lw,
                                ls=ls, shrinkA=9, shrinkB=9, mutation_scale=9,
                                connectionstyle=f"arc3,rad={rad}"))


def node(ax, xy, lab, col):
    ax.add_patch(plt.Circle(xy, 0.12, color=col, zorder=3))
    ax.text(*xy, lab, ha="center", va="center", color="white", fontsize=6.5, zorder=4, fontweight="bold")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/synthetic_study")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    maskings = [("confounder", 1), ("source", 4), ("mediator", 2), ("hub", 3), ("random", 5)]
    fig, axs = plt.subplots(2, 5, figsize=(16, 6.8))
    for col, (m, seed) in enumerate(maskings):
        ds = generate(SCMConfig(n_samples=200, n_observed=8, n_hidden=2, masking=m, hidden_children=3,
                                expected_degree=2.0), seed=seed)
        p, K = len(ds.observed_names), ds.H.shape[1]
        pos = np.vstack([circle(p), circle(K, 1.65, np.pi / 2 - np.pi / K)])
        ax = axs[0, col]
        for i, j in zip(*np.nonzero(ds.A)):
            arrow(ax, pos[i], pos[j], PURPLE if i >= p else "black", ls="--" if i >= p else "-")
        for i in range(p):
            node(ax, pos[i], ds.observed_names[i], "#444444")
        for k in range(K):
            node(ax, pos[p + k], ds.hidden_names[k], PURPLE)
        ax.set_title(f"masking = {m}\nfull DAG (hidden nodes in purple)", fontsize=9)
        ax = axs[1, col]
        dag = ds.dag_observed
        for i, j in zip(*np.nonzero(ds.D)):
            arrow(ax, pos[i], pos[j], "black" if dag[i, j] else BLUE)
        for i, j in zip(*np.nonzero(np.triu(ds.B, 1))):
            arrow(ax, pos[i], pos[j], RED, ls=":", both=True, rad=0.25)
        for i in range(p):
            node(ax, pos[i], ds.observed_names[i], "#444444")
        ax.set_title("latent projection over observed nodes", fontsize=9)
        for ax in axs[:, col]:
            ax.set_xlim(-2, 2); ax.set_ylim(-2, 2); ax.set_aspect("equal"); ax.axis("off")
    handles = [plt.Line2D([], [], color=c, ls=ls, lw=1.6) for c, ls in
               (("black", "-"), (PURPLE, "--"), (BLUE, "-"), (RED, ":"))]
    fig.legend(handles, ["edge between observed nodes", "edge out of a hidden node",
                         "projected edge created by a hidden mediator", "bidirected: hidden confounding"],
               loc="lower center", ncol=4, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "masking_examples.png", dpi=160)
    plt.close(fig)

    # mechanisms: one parent -> one child, 1500 samples
    fig, axs = plt.subplots(1, 5, figsize=(15, 3))
    for ax, mech in zip(axs, ("linear", "additive", "mlp", "nonadditive", "pnl")):
        ds = generate(SCMConfig(n_samples=1500, n_observed=2, n_hidden=0, masking="random", mechanism=mech,
                                expected_degree=1.0, noise_frac=0.2, env_target="none"), seed=7)
        X = ds.df[ds.observed_names].to_numpy()
        par, ch = (0, 1) if ds.A[0, 1] else (1, 0)
        ax.scatter(X[:, par], X[:, ch], s=2, alpha=0.4, color=BLUE)
        ax.set_title(mech, fontsize=9)
        ax.set_xlabel("parent"); ax.set_ylabel("child")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Mechanism families (one parent, noise share 0.2, standardised)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "mechanisms.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
