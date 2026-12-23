"""Charts and pooled tables of the E06 + E04 report.   PYTHONPATH=src python docs/backlog/E04_E06_report/make_figures.py"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT, HERE = Path(__file__).resolve().parents[3], Path(__file__).parent
sys.path.insert(0, str(ROOT / "docs/backlog/E04a"))
import patterns as P
from cei_ivae.proxy.signed_analysis import boot

OUT = HERE / "figures"
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "axes.edgecolor": MUTED, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "pdf.fonttype": 42, "axes.axisbelow": True})
CS, NS = (4, 10, 18), (1000, 5000, 20000)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def bias():
    t = pd.concat([pd.read_csv(ROOT / f"docs/backlog/E06/{f}.csv") for f in ("signed_bias", "signed_bias_22dec_c10")])
    t = t[(t.cell == "pure_child") & (t.arm == "mean") & (t.n == 5000)]
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    c = np.linspace(4, 20, 200)
    ax.axhline(0, color=MUTED, lw=.8)
    for y, col, lab, inp, va in ((1 / c, ORANGE, "tested pair hidden: $+1/c$", "lpo", "bottom"),
                                 (-1 / (c - 1), BLUE, "sees all: $-1/(c-1)$", "full", "top")):
        ax.plot(c, y, color=col, lw=1.6)
        ax.text(20, y[-1] + (.045 if va == "bottom" else -.05), lab, ha="right", va=va)
        for p, m, dx in (("exact", "o", -.18), ("pca", "s", .18)):
            h = t[t.proxy == f"{p}|{inp}"]
            ax.plot(h.c + dx, h.signed, m, color=col, ms=7, mec="white", mew=1)
    for p, m in (("perfect encoder", "o"), ("PCA", "s")):
        ax.plot([], [], m, color=MUTED, ms=7, mec="white", label=p)
    ax.set_xticks([6, 10, 18], ["6\n(E06)", "10\n(22 Dec)", "18\n(E06)"])
    ax.set_xlabel("$c$, number of variables pushed by the hidden cause")
    ax.set_ylabel("leftover correlation\n(should be 0)")
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.0), handletextpad=.1)
    save(fig, "e06_bias")


def false_alarms():
    t = pd.read_csv(ROOT / "docs/backlog/E06/spread.csv")
    t = t[t.proxy.str.startswith("exact") & (t.n == 5000)]
    fig, ax = plt.subplots(figsize=(5.6, 2.5))
    ax.axhline(1, color=INK, lw=1, ls=(0, (4, 3)))
    ax.text(12, 1.06, "intended: 1%", va="bottom", ha="center", color=MUTED, fontsize=8.5)
    for arm, col, lab, m in (("calibrated", ORANGE, "tested pair hidden, calibrated rule", "s"), ("variance", BLUE, "sees all, + missing spread", "o")):
        h = t[t.arm == arm].sort_values("c")
        ax.plot(h.c, 100 * h.reject, "-" + m, color=col, lw=1.8, ms=7, mec="white", mew=1, label=lab)
        for x, y in zip(h.c, 100 * h.reject):
            ax.text(x, y + (.28 if arm == "calibrated" else -.28), f"{y:.1f}%", ha="center", va="bottom" if arm == "calibrated" else "top", fontsize=8.5)
    ax.set_xticks([6, 10, 18])
    ax.set_xlim(5, 19)
    ax.set_ylim(-.55, 5.2)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_xlabel("$c$, number of variables pushed by the hidden cause")
    ax.set_ylabel("false alarms (%)")
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.0), handletextpad=.4)
    save(fig, "e06_false_alarms")


def lines(ax, g, sel, q, col, m, lab, ls="-"):
    h = g[(g.proxy == sel[0]) & (g.arm == sel[1])]
    b = [boot(h[h.n == n][q]) for n in NS]
    x = np.log10(NS)
    ax.fill_between(x, [r["lo"] for r in b], [r["hi"] for r in b], color=col, alpha=.13, lw=0)
    ax.plot(x, [r["mean"] for r in b], ls, marker=m, color=col, lw=1.8, ms=6.5, mec="white", mew=1, label=lab)


def axis_n(ax):
    ax.set_xticks(np.log10(NS), ["1,000", "5,000", "20,000"])
    ax.grid(axis="y", color=GRID, lw=.6)


def exact(g):
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 4.5), sharex=True, sharey=True)
    for r, inp in enumerate(("full", "lpo")):
        for ax, c in zip(axes[r], CS):
            h = g[g.c == c]
            lines(ax, h, (f"exact|{inp}", "mean"), "false_links", BLUE, "o", "no correction")
            lines(ax, h, (f"exact|{inp}", "variance"), "false_links", ORANGE, "s", "+ missing spread")
            if inp == "lpo":
                lines(ax, h, ("exact|lpo", "calibrated"), "false_links", AQUA, "D", "calibrated rule")
            axis_n(ax)
            if r == 0:
                ax.set_title(f"$c={c}$", fontsize=9.5)
        axes[r][0].set_ylabel(("sees all" if inp == "full" else "tested pair hidden") + "\nfalse links per graph")
    axes[1][1].set_xlabel("number of rows")
    ha, la = axes[1][2].get_legend_handles_labels()
    fig.legend(ha, la, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.52, .95))
    save(fig, "e04_exact")


def trade(g):
    """Calibrated rule, pair hidden, N = 5,000: false links added among O pairs, removed among C pairs."""
    d = P.differences(g).query("arm == 'calibrated' and n == 5000").set_index(["proxy", "c", "quantity"])["mean"]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.3), sharey=True)
    for ax, (p, nm) in zip(axes, (("exact|lpo", "perfect encoder"), ("pca|lpo", "PCA"), ("ivae|lpo", "iVAE"))):
        for x, c in enumerate(CS):
            o, cc = d[(p, c, "O_linked")], d[(p, c, "C_linked")]
            ax.bar(x, o, .55, color=ORANGE, ec="white", lw=1, label="other pairs" if x == 0 else None)
            ax.bar(x, cc, .55, bottom=o if cc > 0 else 0, color=BLUE, ec="white", lw=1, label="pairs that share a hidden cause" if x == 0 else None)
            top = o + max(cc, 0)
            ax.text(x, top + 2, f"net {d[(p, c, 'false_links')]:+.0f}".replace("-", "\u2212"), ha="center", va="bottom", fontsize=8.5)
        ax.axhline(0, color=MUTED, lw=.8)
        ax.set_xticks(range(3), [f"$c={c}$" for c in CS])
        ax.set_title(nm, fontsize=9.5)
        ax.grid(axis="y", color=GRID, lw=.6)
        ax.margins(y=.15)
    axes[0].set_ylabel("change in false links")
    ha, la = axes[0].get_legend_handles_labels()
    fig.legend(ha, la, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.52, .97))
    save(fig, "e04_trade")


def learned(g):
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.5), sharey=True)
    for ax, c in zip(axes, CS):
        h = g[g.c == c]
        lines(ax, h, ("lrps_ges", "baseline"), "skel_f1", AQUA, "D", "LRpS + GES")
        lines(ax, h, ("ivae|full", "variance"), "skel_f1", BLUE, "o", "iVAE sees all, + missing spread")
        lines(ax, h, ("none", "mean"), "skel_f1", ORANGE, "s", "no proxy")
        axis_n(ax)
        ax.set_title(f"$c={c}$", fontsize=9.5)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("graph score F1")
    axes[1].set_xlabel("number of rows")
    ha, la = axes[0].get_legend_handles_labels()
    fig.legend(ha, la, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.52, .95))
    save(fig, "e04_learned")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    bias(); false_alarms()
    halves = [P.load(ROOT / f"results/backlog/{t}").assign(half=t) for t in ("E04a", "E04b") if (ROOT / f"results/backlog/{t}/corrections/parts").exists()]
    g = pd.concat(halves, ignore_index=True)
    if len(halves) == 2:
        assert not set(halves[0].seed) & set(halves[1].seed)
        (HERE / "pooled").mkdir(exist_ok=True)
        P.write(g, HERE / "pooled")
    exact(g); trade(g); learned(g)
