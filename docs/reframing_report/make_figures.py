"""Charts of the plain-language report, read from the 22 Dec runs (results/signed) and docs/signed_coupling/*.csv.

    PYTHONPATH=src python docs/reframing_report/make_figures.py

The two "bill" charts are exact arithmetic (Section 7 and 9 of the report), not simulations.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cei_ivae.proxy.signed_analysis import WORLD, boot
from cei_ivae.proxy.signed_study import load_tables

ROOT = Path(__file__).resolve().parents[2]
OUT, CSV, RAW = Path(__file__).parent / "figures", ROOT / "docs/signed_coupling", ROOT / "results/signed"
BLUE, ORANGE, AQUA, GREY, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#a9adb3", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "axes.edgecolor": MUTED, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.labelcolor": INK, "text.color": INK,
                     "pdf.fonttype": 42, "axes.axisbelow": True})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def bill(rows, name, height):
    """Horizontal bars: amount of shared variation removed, against the right amount (1.00)."""
    fig, ax = plt.subplots(figsize=(6.3, height))
    for y, (label, v, note) in enumerate(rows):
        ok = abs(v - 1) < 1e-9
        ax.barh(y, v, .55, color=AQUA if ok else (BLUE if v > 1 else ORANGE))
        ax.text(max(v, 1) + .03, y, f"{v:.2f}   {note}", va="center")
    ax.axvline(1, color=INK, lw=1, ls=(0, (4, 3)))
    ax.text(1, -.62, "right amount = 1.00", ha="center", va="bottom", color=MUTED, fontsize=8)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - .5, -.6)
    ax.set_xlim(0, 2.05)
    ax.set_xticks([0, .5, 1])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("part of the bill that is paid", loc="left")
    save(fig, name)


def f1_dots():
    g = load_tables(RAW / "signed")["graphs"].groupby(WORLD + ["proxy", "arm"]).skel_f1.mean().reset_index()
    rows = [("pca|full", "PCA"), ("vae|full", "VAE"), ("ivae|full", "iVAE"), ("pca|lpo", "PCA"), ("vae|lpo", "VAE"),
            ("ivae|lpo", "iVAE")]
    ys = [0, 1, 2, 3.7, 4.7, 5.7]
    fig, ax = plt.subplots(figsize=(6.3, 3.2))
    for y, (p, _) in zip(ys, rows):
        m = {a: boot(g[(g.proxy == p) & (g.arm == a)].skel_f1) for a in ("native", "reflected")}
        ax.plot([m["native"]["mean"], m["reflected"]["mean"]], [y, y], color=GRID, lw=4, zorder=1)
        for a, c, k, lab in (("native", BLUE, "o", "proxy as trained"), ("reflected", ORANGE, "s", "same proxy, error mirrored")):
            ax.plot([m[a]["lo"], m[a]["hi"]], [y, y], color=c, lw=1.2, zorder=2)
            ax.plot(m[a]["mean"], y, k, color=c, ms=8, mec="white", mew=1, zorder=3, label=lab if y == 0 else None)
            ax.text(m[a]["mean"], y - .28, f"{m[a]['mean']:.2f}", ha="center", va="bottom", fontsize=8,
                    bbox=dict(fc="white", ec="none", pad=.6), zorder=4)
    base = g[g.proxy == "none"].skel_f1.mean()
    ax.axvline(base, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=0)
    ax.text(base, 2.85, f"no proxy: {base:.3f}", ha="center", va="center", color=MUTED, fontsize=8,
            bbox=dict(fc="white", ec="none", pad=1.5))
    ax.set_yticks(ys, [r[1] for r in rows])
    ax.set_ylim(6.9, -.9)
    ax.set_xlim(.2, .85)
    for y, s in ((1, "sees all\nvariables"), (4.7, "tested pair\nhidden")):
        ax.text(-.12, y, s, transform=ax.get_yaxis_transform(), ha="right", va="center", color=MUTED)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("graph score F1 (1 = perfect graph)")
    ax.grid(axis="x", color=GRID, lw=.6)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.45, 1.0), handletextpad=.2)
    save(fig, "f1_mirror")


def bias():
    n = pd.read_csv(CSV / "null.csv")
    n = n[(n.cell == "pure_child") & (n.arm == "mean") & (n.n == 5000)].set_index("proxy").abs_target
    c = np.arange(4, 21)
    fig, ax = plt.subplots(figsize=(6.3, 2.7))
    ax.axhline(0, color=INK, lw=.8)
    ax.plot(c, 1 / c, color=ORANGE, lw=2)
    ax.plot(c, -1 / (c - 1), color=BLUE, lw=2)
    ax.plot(10, n["exact|lpo"], "s", color=ORANGE, ms=8, mec="white")
    ax.plot(10, -n["exact|full"], "o", color=BLUE, ms=8, mec="white")
    ax.annotate(f"measured +{n['exact|lpo']:.3f}", (10, n["exact|lpo"]), (10.4, .165), fontsize=8.5)
    ax.annotate(f"measured −{n['exact|full']:.3f}", (10, -n["exact|full"]), (10.4, -.205), fontsize=8.5)
    ax.text(20.3, .085, "tested pair hidden: +1/c", ha="right", va="bottom")
    ax.text(20.3, -.095, "sees all variables: −1/(c−1)", ha="right", va="top")
    ax.text(4, .012, "correct answer: 0", color=MUTED, fontsize=8.5)
    ax.set_xticks([4, 6, 10, 14, 18])
    ax.set_xlabel("c = number of variables influenced by the hidden cause")
    ax.set_ylabel("leftover correlation")
    ax.grid(axis="y", color=GRID, lw=.6)
    save(fig, "bias")


def corrections():
    d = pd.read_csv(CSV / "corrections.csv")
    d = d[d.cell == "sparse"].set_index(["proxy", "arm"])
    groups = [("Perfect encoder, sees all variables", "exact|full", [("mean", "no correction"), ("variance", "add the missing spread")]),
              ("Perfect encoder, tested pair hidden", "exact|lpo", [("mean", "no correction"), ("variance", "add the missing spread"),
                                                                 ("calibrated", "calibrated rule")]),
              ("Trained PCA, tested pair hidden", "pca|lpo", [("mean", "no correction"), ("variance", "add the missing spread"),
                                                             ("calibrated", "calibrated rule")])]
    fig, ax = plt.subplots(figsize=(6.3, 3.7))
    y, ticks, labs = 0, [], []
    for title, p, arms in groups:
        ax.text(0, y - .05, title, fontweight="bold", va="center", fontsize=8.5,
                bbox=dict(fc="white", ec="none", pad=1))
        y += .85
        for a, lab in arms:
            cc, oo = d.loc[(p, a), "C_linked"], d.loc[(p, a), "O_linked"]
            ax.barh(y, cc, .6, color=BLUE, label="pairs that share a hidden cause" if not ticks else None)
            ax.barh(y, oo, .6, left=cc, color=ORANGE, ec="white", lw=1, label="other pairs" if not ticks else None)
            ax.text(cc + oo + 1.5, y, f"{cc:.0f} + {oo:.0f}" if cc + oo > 1 else "0.4 in total", va="center", fontsize=8.5)
            ticks.append(y); labs.append(lab)
            y += .8
        y += .35
    ax.set_yticks(ticks, labs)
    ax.set_ylim(y - .5, -.5)
    ax.set_xlim(0, 122)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("false links per graph (30 variables)")
    ax.grid(axis="x", color=GRID, lw=.6)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.4, 1.0))
    save(fig, "corrections")


def swap():
    s = pd.read_csv(CSV / "swap_reproduced.csv").set_index("proxy")
    rows = [("pca|full", "PCA, sees all"), ("ivae|full", "iVAE, sees all"), ("ivae|lpo", "iVAE, pair hidden")]
    fig, ax = plt.subplots(figsize=(6.3, 2.2))
    for y, (p, _) in enumerate(rows):
        for dy, k, c, lab in ((-.2, "own", BLUE, "mirror only this pair's own tests"), (.2, "rest", ORANGE, "mirror every other pair's tests")):
            v = 100 * s.loc[p, k]
            ax.barh(y + dy, v, .36, color=c, label=lab if y == 0 else None)
            ax.text(v + 1.5, y + dy, f"{v:.0f}%", va="center", fontsize=8.5)
    ax.set_yticks(range(3), [r[1] for r in rows])
    ax.set_ylim(2.5, -.5)
    ax.set_xlim(0, 108)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("share of the link changes that come back (%)")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.4, 1.0))
    save(fig, "swap")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    bill([("the true sun H", 1, "settled: no link"), ("proxy Z+", 1, "settled: no link"),
          ("proxy Z0 (neutral error)", 4 / 9, "0.56 unpaid: false link"), ("proxy Z−", 1 / 9, "0.89 unpaid: false link")], "bill_four", 2.0)
    M, L = 10 / 11, 8 / 9
    bill([("sees all: plain", 1 / M, "0.10 too much: false link"), ("sees all: + missing spread", 1, "exact"),
          ("pair hidden: plain", L, "0.11 unpaid: false link"), ("pair hidden: + missing spread", L ** 2, "0.21 unpaid: worse"),
          ("pair hidden: calibrated", 1, "exact")], "bill_ten", 2.4)
    f1_dots(); bias(); corrections(); swap()
