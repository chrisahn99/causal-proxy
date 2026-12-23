"""Charts of the E01 + E17 report.   PYTHONPATH=src python docs/backlog/E01_E17_report/make_figures.py"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "docs/backlog/E01"), str(ROOT / "docs/backlog/E17")]
from cei_ivae.proxy.signed_analysis import WORLD, boot
from cei_ivae.proxy.signed_study import load_tables

OUT = Path(__file__).parent / "figures"
BLUE, ORANGE, GREY, INK, MUTED, GRID = "#257de0", "#f47230", "#a9adb3", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "axes.edgecolor": MUTED, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.labelcolor": INK, "text.color": INK,
                     "pdf.fonttype": 42, "axes.axisbelow": True})
NAMES = [("pca|full", "PCA"), ("vae|full", "VAE"), ("ivae|full", "iVAE"), ("pca|lpo", "PCA"), ("vae|lpo", "VAE"), ("ivae|lpo", "iVAE")]
YS = [0, 1, 2, 3.7, 4.7, 5.7]


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def encoder_axis(ax):
    ax.set_yticks(YS, [n for _, n in NAMES])
    ax.set_ylim(6.4, -.7)
    for y, s in ((1, "sees all\nvariables"), (4.7, "tested pair\nhidden")):
        ax.text(-.12, y, s, transform=ax.get_yaxis_transform(), ha="right", va="center", color=MUTED)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=.6)


def e01_levels(g):
    fig, ax = plt.subplots(figsize=(6.3, 3.1))
    for y, (p, _) in zip(YS, NAMES):
        m = {a: boot(g[(g.proxy == p) & (g.arm == a)].skel_f1) for a in ("native", "reflected")}
        ax.plot([m["native"]["mean"], m["reflected"]["mean"]], [y, y], color=GRID, lw=4, zorder=1)
        for a, c, k, lab in (("native", BLUE, "o", "proxy as trained"), ("reflected", ORANGE, "s", "same proxy, error mirrored")):
            ax.plot([m[a]["lo"], m[a]["hi"]], [y, y], color=c, lw=1.2, zorder=2)
            ax.plot(m[a]["mean"], y, k, color=c, ms=8, mec="white", mew=1, zorder=3, label=lab if y == 0 else None)
            ax.text(m[a]["mean"], y - .24, f"{m[a]['mean']:.2f}", ha="center", va="bottom", fontsize=8, zorder=4,
                    bbox=dict(fc="white", ec="none", pad=.5))
    base = g[g.proxy == "none"].skel_f1.mean()
    ax.axvline(base, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=0)
    ax.text(base, 2.87, f"no proxy: {base:.2f}", ha="center", va="center", color=MUTED, fontsize=8, bbox=dict(fc="white", ec="none", pad=1.5))
    encoder_axis(ax)
    ax.set_xlim(.2, .85)
    ax.set_xlabel("graph score F1 (1 = perfect graph)")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.45, 1.0), handletextpad=.2)
    save(fig, "e01_levels")


def e01_worlds(new, old):
    fig, ax = plt.subplots(figsize=(6.3, 3.3))
    rng = np.random.default_rng(0)
    for y, (p, _) in zip(YS, NAMES):
        for g, dy, c, k, lab in ((new, -.17, BLUE, "o", "E01: 20 new worlds"), (old, .2, GREY, "D", "22 December: 12 worlds")):
            w = g[g.proxy == p].pivot_table(index="seed", columns="arm", values="skel_f1")
            d = w.reflected - w.native
            ax.plot(d, y + dy + rng.uniform(-.07, .07, len(d)), k, color=c, ms=4, mec="white", mew=.5, alpha=.75,
                    label=lab if y == 0 else None)
            ax.plot([d.mean()] * 2, [y + dy - .17, y + dy + .17], color=INK, lw=1.8, zorder=4)
    ax.axvline(0, color=INK, lw=.9)
    encoder_axis(ax)
    ax.set_xlabel("change of F1 when the error is mirrored (one dot = one world, black bar = average)")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.45, 1.0), handletextpad=.2)
    save(fig, "e01_worlds")


def e17_distance():
    m = pd.read_csv(ROOT / "docs/backlog/E17/matched.csv")
    m = m[m.tolerance.str.startswith("strict") & (m.group == "any") & (m.c != "all")].astype({"c": int}).set_index("c")
    o = load_tables(ROOT / "results/signed/signed")["graphs"]
    o = o[(o.n == 5000) & (o.arm == "reflected") & o.proxy.str.endswith("|full")].groupby(["c", "seed"]).jaccard.mean()
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    for y, c in enumerate((4, 10, 18)):
        a = [m.loc[c, f"jaccard_{k}"] * 100 for k in ("mean", "lo", "hi")]
        b = [boot(o.loc[c])[k] * 100 for k in ("mean", "lo", "hi")]
        print("mirror", c, np.round(b, 1), "natural", np.round(a, 1))
        for dy, (v, lo, hi), col, lab in ((-.2, a, BLUE, "two untouched encoders with equal scores (E17)"), (.2, b, ORANGE, "one encoder and its mirror image (22 Dec)")):
            ax.barh(y + dy, v, .36, color=col, label=lab if y == 0 else None)
            ax.plot([lo, hi], [y + dy] * 2, color=INK, lw=1)
            ax.text(hi + 1.2, y + dy, f"{v:.0f}%", va="center", fontsize=8.5)
    ax.set_yticks(range(3), [f"c = {c}" for c in (4, 10, 18)])
    ax.set_ylim(2.5, -.5)
    ax.set_xlim(0, 80)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("share of the links that differ between the two graphs (%)")
    ax.legend(frameon=False, ncol=1, loc="lower left", bbox_to_anchor=(0, 1.0))
    save(fig, "e17_distance")


def e17_average():
    from reading import pairs
    x = pairs()
    x = x[(x.c == 4) & (x.dr2 <= .01) & ((x.leak_a - x.leak_b).abs() <= .005) & (x.kind_a == "pca") & (x.kind_b != "pca")]
    w = x.groupby("seed")[["f1_a", "f1_b", "r2_a", "r2_b", "leak_a", "leak_b", "leak_gap_pairwise"]].mean()
    print(w.round(3), len(x), (x.f1_b > x.f1_a).sum())
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    for y, r in enumerate(w.itertuples()):
        ax.plot([r.f1_a, r.f1_b], [y, y], color=GRID, lw=4, zorder=1)
        ax.plot(r.f1_a, y, "o", color=BLUE, ms=8, mec="white", label="PCA" if y == 0 else None)
        ax.plot(r.f1_b, y, "s", color=ORANGE, ms=8, mec="white", label="other encoder(s) with the same average scores" if y == 0 else None)
        ax.text(r.f1_a - .012, y, f"{r.f1_a:.2f}", ha="right", va="center", fontsize=8)
        ax.text(r.f1_b + .012, y, f"{r.f1_b:.2f}", ha="left", va="center", fontsize=8)
    ax.set_yticks(range(len(w)), [f"world {s}" for s in w.index])
    ax.set_ylim(len(w) - .5, -.5)
    ax.set_xlim(.1, .6)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=.6)
    ax.set_xlabel("graph score F1")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.45, 1.0), handletextpad=.2)
    save(fig, "e17_average")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    g = {k: load_tables(ROOT / p)["graphs"] for k, p in (("new", "results/backlog/E01/signed"), ("old", "results/signed/signed"))}
    g = {k: v[v.c == 10].groupby(WORLD + ["proxy", "arm"]).skel_f1.mean().reset_index() for k, v in g.items()}
    e01_levels(g["new"]); e01_worlds(g["new"], g["old"]); e17_distance(); e17_average()
