"""Charts of the E15 report, from the committed tables.   PYTHONPATH=src python docs/backlog/E15/make_figures.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "axes.edgecolor": MUTED, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "pdf.fonttype": 42, "axes.axisbelow": True})


def save(fig, name):
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / f"figures/{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def false_links():
    w = pd.read_csv(HERE / "worlds.csv").pivot(index=["c", "seed"], columns="arm", values="false_links")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.2), sharex=True, sharey=True)
    for ax, (p, nm) in zip(axes, (("pca", "PCA"), ("ivae", "iVAE"))):
        ax.plot([0, 210], [0, 210], color=MUTED, lw=.9, zorder=1)
        for c, col, m in ((4, BLUE, "o"), (10, ORANGE, "s"), (18, AQUA, "D")):
            h = w.loc[c]
            ax.plot(h[f"{p}|full"], h[f"{p}|split"], m, color=col, ms=6.5, mec="white", mew=.9, label=f"$c={c}$")
        ax.set_title(nm, fontsize=9.5)
        ax.set_xlabel("false links, guesser trained on all rows")
        ax.set_aspect("equal")
        ax.grid(color=GRID, lw=.6)
    hi = 10 * (int(w.drop(columns="none").max().max()) // 10 + 1)
    axes[0].set_xticks(range(0, hi, 50)); axes[0].set_yticks(range(0, hi, 50))
    axes[0].set_xlim(0, hi); axes[0].set_ylim(0, hi)
    axes[0].set_ylabel("false links, rows split")
    axes[0].text(.05, .93, "on the line: splitting\nchanged nothing", transform=axes[0].transAxes, color=MUTED, fontsize=8, va="top")
    ha, la = axes[0].get_legend_handles_labels()
    fig.legend(ha, la, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.52, .95), handletextpad=.1)
    save(fig, "false_links")


def leftover():
    t = pd.read_csv(HERE / "controls_means.csv").set_index(["arm", "c"]).signed_C
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, (p, nm) in zip(axes, (("pca", "PCA"), ("ivae", "iVAE"))):
        ax.axhline(0, color=MUTED, lw=.9)
        for k, (a, col, lab) in enumerate((("full", BLUE, "sees all, all rows"), ("split", ORANGE, "sees all, rows split"),
                                           ("lpo", AQUA, "tested pair hidden"))):
            for x, c in enumerate((4, 10, 18)):
                v = t[(f"{p}|{a}", c)]
                ax.bar(x + .3 * (k - 1), v, .28, color=col, label=lab if x == 0 else None)
                ax.text(x + .3 * (k - 1), v + (.006 if v > 0 else -.006), f"{v:+.2f}".replace("0.", ".").replace("-", "\u2212"), ha="center",
                        va="bottom" if v > 0 else "top", fontsize=6.8)
        ax.set_xticks(range(3), [f"$c={c}$" for c in (4, 10, 18)])
        ax.set_title(nm, fontsize=9.5)
        ax.grid(axis="y", color=GRID, lw=.6)
        ax.margins(y=.12)
    axes[0].set_ylabel("average leftover\n(should be 0)")
    ha, la = axes[0].get_legend_handles_labels()
    fig.legend(ha, la, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.52, .95))
    save(fig, "leftover")


false_links(); leftover()
