"""Charts of the E20 report.   PYTHONPATH=src python docs/backlog/E20/report/make_figures.py   (reads the csv tables)"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
TAB, OUT = HERE.parent, HERE / "figures"
BLUE, ORANGE, AQUA, GREY, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#8a8f96", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "axes.edgecolor": MUTED, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.labelcolor": INK, "text.color": INK,
                     "pdf.fonttype": 42, "axes.axisbelow": True})
ENC = [("vae|full", "VAE", 0), ("ivae|full", "iVAE", 1), ("vae|lpo", "VAE", 2.6), ("ivae|lpo", "iVAE", 3.6)]


def rows(axes):
    axes[0].set_yticks([y for *_, y in ENC], [n for _, n, _ in ENC])
    axes[0].set_ylim(4.15, -.55)
    for y, s in ((.5, "sees all\nvariables"), (3.1, "tested pair\nhidden")):
        axes[0].text(-.2, y, s, transform=axes[0].get_yaxis_transform(), ha="right", va="center", color=MUTED)
    for ax in axes:
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, lw=.6)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def gains():
    d = pd.read_csv(TAB / "f1_by_training.csv")
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.9), sharex=True, sharey=True, gridspec_kw=dict(wspace=.09))
    for ax, c in zip(axes, ("4", "10", "18")):
        for (p, _, y) in ENC:
            for m, dy, col, k, lab in (("0", -.25, GREY, "D", "1st training (22 Dec)"), ("1", 0, BLUE, "o", "2nd training"), ("2", .25, AQUA, "s", "3rd training")):
                r = d[(d.training == m) & (d.proxy == p) & (d.c.astype(str) == c)].iloc[0]
                ax.plot([r.lo, r.hi], [y + dy] * 2, color=col, lw=1.4)
                ax.plot(r["mean"], y + dy, k, color=col, ms=6, mec="white", mew=.7, label=lab if (y == 0 and c == "4") else None)
        ax.axvline(0, color=INK, lw=.9)
        ax.set_title(f"c = {c}", fontsize=9, loc="left")
        ax.set_xticks([0, .1, .2, .3])
    rows(axes)
    axes[1].set_xlabel("change of the graph score F1 when the error is mirrored")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, .97), handletextpad=.2)
    save(fig, "e20_gains")


def distance():
    d = pd.read_csv(TAB / "graph_distance.csv")
    d = d[d.c.astype(str) == "all"].set_index(["proxy", "pair"])
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True, gridspec_kw=dict(wspace=.08))
    for ax, v, t, hi in zip(axes, ("links", "tests"), ("links of the graph that differ (%)", "answers that differ, fixed list of tests (%)"), (70, 35)):
        for (p, _, y) in ENC:
            for pair, dy, col, lab in (("two trainings", -.2, BLUE, "same encoder, trained twice"), ("proxy and mirror", .2, ORANGE, "one encoder and its mirror image")):
                r = d.loc[(p, pair)] * 100
                ax.barh(y + dy, r[v], .35, color=col, label=lab if (y == 0 and v == "links") else None)
                ax.plot([r[f"{v}_lo"], r[f"{v}_hi"]], [y + dy] * 2, color=INK, lw=1)
                ax.text(r[f"{v}_hi"] + hi * .02, y + dy, f"{r[v]:.0f}", va="center", fontsize=8.5)
        ax.set_xlim(0, hi)
        ax.set_xlabel(t)
    rows(axes)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, .93))
    save(fig, "e20_distance")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    gains(); distance()
