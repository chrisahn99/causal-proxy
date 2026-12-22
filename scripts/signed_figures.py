"""Figures of the signed-coupling study, read from the raw parts and docs/signed_coupling/*.csv.

    python scripts/signed_figures.py --root results/signed --out docs/signed_coupling/figures

fig_reflection   graph F1 at equal scores: native, reflected and zero-coupling block (study 'signed')
fig_bias         sign of the bias against c: closed form of Prop. 3 and refitted null simulations (study 'null')
fig_corrections  wrongly linked pairs per correction, full input and pair withheld (study 'corrections')
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cei_ivae.proxy.linear_world import pure_child_world
from cei_ivae.proxy.signed_analysis import WORLD, boot
from cei_ivae.proxy.signed_study import load_tables

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
NAMES = {"pca": "PCA", "vae": "VAE", "ivae": "iVAE", "fa": "FA", "exact": "exact posterior"}
W = 3.35                                        # one IJCAI column, inches
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.edgecolor": MUTED, "axes.linewidth": .6,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.labelcolor": INK, "text.color": INK, "pdf.fonttype": 42, "axes.axisbelow": True})


def reflection(t, ax):
    g = t["graphs"].groupby(WORLD + ["proxy", "arm"]).skel_f1.mean().reset_index()
    rows = [f"{k}|{e}" for e in ("full", "lpo") for k in ("pca", "vae", "ivae")]
    ys = [0, 1, 2, 3.6, 4.6, 5.6]
    for y, p in zip(ys, rows):
        m = {a: boot(g[(g.proxy == p) & (g.arm == a)].skel_f1) for a in ("native", "reflected", "zero")}
        ax.plot([m["native"]["mean"], m["reflected"]["mean"]], [y, y], color=GRID, lw=3, zorder=1)
        for a, c, mk in (("zero", AQUA, "D"), ("native", BLUE, "o"), ("reflected", ORANGE, "s")):
            ax.plot([m[a]["lo"], m[a]["hi"]], [y, y], color=c, lw=1, zorder=2)
            ax.plot(m[a]["mean"], y, mk, color=c, ms=5.5, mec="white", mew=.8, zorder=3,
                    label={"zero": "zero coupling", "native": "native", "reflected": "reflected"}[a] if y == 0 else None)
    naive = g[g.proxy == "none"].skel_f1.mean()
    ax.axvline(naive, color=MUTED, lw=.8, ls=(0, (4, 3)))
    ax.text(naive - .006, -1.0, "PC without proxy", ha="right", va="center", color=MUTED, fontsize=6.5)
    ax.set_yticks(ys, [NAMES[p.split("|")[0]] for p in rows])
    ax.set_ylim(6.2, -1.4)
    for y, s in ((1, "full input"), (4.6, "pair withheld")):
        ax.text(-0.17, y, s, transform=ax.get_yaxis_transform(), rotation=90, ha="center", va="center", color=MUTED)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("skeleton F1 (same recovery $R^2$ and leakage for native and reflected)")
    ax.grid(axis="x", color=GRID, lw=.5)
    h, lab = ax.get_legend_handles_labels()
    ax.legend([h[i] for i in (1, 2, 0)], [lab[i] for i in (1, 2, 0)], frameon=False, ncol=3, loc="lower center",
              bbox_to_anchor=(.45, 1.0), handletextpad=.2, columnspacing=1)


def bias(null, ax):
    c = np.arange(4, 21)
    ax.axhline(0, color=MUTED, lw=.6)
    ax.plot(c, -1 / (c - 1), color=BLUE, lw=1.6)
    ax.plot(c, 1 / c, color=ORANGE, lw=1.6)
    ax.text(20.2, -1 / 19 - .065, "full input, $-1/(c-1)$", ha="right", va="top")
    ax.text(20.2, 1 / 20 + .065, "pair withheld, $+1/c$", ha="right", va="bottom")
    z = null[(null.cell == "pure_child") & (null.arm == "mean") & (null.n == null.n.max())].copy()
    # loadings have random signs: read each bias relative to the sign of the confounder's own contribution
    cov = {k: pure_child_world(*k).cov for k in z[["c", "seed"]].drop_duplicates().itertuples(index=False, name=None)}
    z["target"] *= [np.sign(cov[c, s][i, j]) for c, s, i, j in zip(z.c, z.seed, z.i, z.j)]
    for (p, cc), h in z.groupby(["proxy", "c"]):
        k, e = p.split("|")
        if k not in ("exact", "pca", "vae"):
            continue
        dx = {"exact": -.35, "pca": 0, "vae": .35}[k]
        ax.plot(cc + dx, h.target.mean(), {"exact": "o", "pca": "s", "vae": "D"}[k], ms=5, mec="white", mew=.7,
                color=BLUE if e == "full" else ORANGE)
    for k, m in (("exact", "o"), ("pca", "s"), ("vae", "D")):
        ax.plot([], [], m, ms=5, color=MUTED, mec="white", mew=.7, label=NAMES[k])
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.45, 1.0), handletextpad=.1, columnspacing=1)
    ax.set_xticks([4, 6, 10, 14, 18])
    ax.set_xlabel("number $c$ of pure children")
    ax.set_ylabel(r"partial correlation $\rho_{ab\cdot\hat z}$" + "\n(truth: 0)")
    ax.grid(axis="y", color=GRID, lw=.5)


def corrections(t, axes):
    g = t["graphs"]
    g = g[g.cell == "sparse"]
    arms = [("mean", "plain mean"), ("variance", "+ variance"), ("draw", "posterior draw"), ("calibrated", "calibrated"),
            ("half", "50% removal")]
    enc = (("exact", BLUE, "o"), ("pca", ORANGE, "s"), ("ivae", AQUA, "D"))
    ref = {r: (g[g.proxy == r].C_linked + g[g.proxy == r].O_linked).mean() for r in ("none", "lrps_ges")}
    for ax, e, title in zip(axes, ("full", "lpo"), ("full input", "pair withheld")):
        for y, (a, _) in enumerate(arms):
            if a == "calibrated" and e == "full":
                ax.text(6, y, "same as + variance", color=MUTED, va="center", fontsize=6.5)
                continue
            for d, (k, c, m) in zip((-.22, 0, .22), enc):
                h = g[(g.proxy == f"{k}|{e}") & (g.arm == a)]
                b = boot(h.C_linked + h.O_linked)
                ax.plot([b["lo"], b["hi"]], [y + d] * 2, color=c, lw=1)
                ax.plot(b["mean"], y + d, m, color=c, ms=4.5, mec="white", mew=.7, label=NAMES[k] if y == 0 else None)
        for r, s in (("none", "no proxy"), ("lrps_ges", "LRpS")):
            ax.axvline(ref[r], color=MUTED, lw=.8, ls=(0, (4, 3)))
            ax.text(ref[r] + (2 if r == "lrps_ges" else -2), -.75, s, color=MUTED, ha="left" if r == "lrps_ges" else "right",
                    fontsize=6.5)
        ax.set_yticks(range(len(arms)), [n for _, n in arms])
        ax.set_ylim(4.5, -1)
        ax.set_xlim(-3, 130)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, fontsize=7.5, pad=2)
        ax.grid(axis="x", color=GRID, lw=.5)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results/signed")
    ap.add_argument("--out", default="docs/signed_coupling/figures")
    a = ap.parse_args()
    out, root = Path(a.out), Path(a.root)
    out.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{name}.{ext}", dpi=220, bbox_inches="tight", metadata={"Creator": None} if ext == "pdf" else None)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(W, 2.3))
    reflection(load_tables(root / "signed"), ax)
    save(fig, "fig_reflection")
    fig, ax = plt.subplots(figsize=(W, 1.9))
    bias(load_tables(root / "null")["null"], ax)
    save(fig, "fig_bias")
    fig, axes = plt.subplots(1, 2, figsize=(2 * W + .3, 1.9), sharey=True)
    corrections(load_tables(root / "corrections"), axes)
    fig.supxlabel("wrongly linked pairs per graph (confounded + other), $c=10$, $N=5{,}000$", fontsize=7.5, y=-.1)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, .98))
    save(fig, "fig_corrections")
