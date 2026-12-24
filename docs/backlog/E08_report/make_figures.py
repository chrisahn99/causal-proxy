"""Charts and the joint table of the E08 report.   python docs/backlog/E08_report/make_figures.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
OUT = HERE / "figures"
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
PURPLE, PINK = "#4a3aa7", "#e87ba4"
plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "axes.edgecolor": MUTED, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "pdf.fonttype": 42, "axes.axisbelow": True})
TASKS = {4: "E08a", 10: "E08b", 18: "E08c"}
NS = [1000, 5000, 20000]
T = pd.concat([pd.read_csv(HERE.parent / t / "regime.csv").assign(c=c) for c, t in TASKS.items()])


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(f"{PNG}/{name}.png", dpi=130, bbox_inches="tight") if PNG else None
    plt.close(fig)


def scores():
    S = [("PC given H", "true sun given", INK, (0, (1, 1.5)), "D"), ("LRpS + GES", "LRpS + GES", AQUA, "-", "o"),
         ("PC", "no proxy", MUTED, "-", "s"), ("ivae full|naive", "iVAE sees all, + missing spread", ORANGE, "-", "o"),
         ("ivae full|none", "iVAE sees all, as trained", ORANGE, (0, (4, 2)), "^"),
         ("ivae hidden|none", "iVAE pair hidden, as trained", BLUE, (0, (4, 2)), "v")]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.9), sharey=True)
    for ax, c in zip(axs, TASKS):
        for m, lab, col, ls, mk in S:
            h = T[(T.c == c) & (T.method == m)].sort_values("n")
            ax.fill_between(range(3), h.skel_f1_lo, h.skel_f1_hi, color=col, alpha=.13, lw=0)
            ax.plot(range(3), h.skel_f1, color=col, ls=ls, marker=mk, lw=1.8, ms=5.5, mec="white", mew=.8, label=lab)
        ax.set_xticks(range(3), ["1,000", "5,000", "20,000"])
        ax.set_xlim(-.2, 2.2), ax.set_ylim(0, 1.03)
        ax.set_title(f"$c={c}$", fontsize=10)
        ax.grid(axis="y", color=GRID, lw=.6)
    axs[0].set_ylabel("F1 (higher is better)")
    axs[1].set_xlabel("rows of data")
    fig.legend(*axs[0].get_legend_handles_labels(), ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(.5, .98))
    save(fig, "e08_scores")


def false_links(n=5000):
    S = [("PC given H", "true sun given"), ("LRpS + GES", "LRpS + GES"), ("PC", "no proxy"),
         ("ivae full|none", "iVAE sees all, as trained"), ("ivae full|naive", "sees all + missing spread"), ("ivae full|half", "sees all, half payment"),
         ("ivae hidden|none", "iVAE pair hidden, as trained"), ("ivae hidden|naive", "pair hidden + missing spread"),
         ("ivae hidden|posterior", "pair hidden, calibrated rule"), ("ivae hidden|half", "pair hidden, half payment")]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.1), sharex=True, sharey=True)
    for ax, c in zip(axs, TASKS):
        h = T[(T.c == c) & (T.n == n)].set_index("method")
        for y, (m, _) in enumerate(S):
            a, b = h.loc[m, "C_linked"], h.loc[m, "O_linked"]
            ax.barh(y, a, color=PURPLE, height=.68, ec="white", lw=.8, label="pairs that share a hidden cause" if y == 0 else None)
            ax.barh(y, b, left=a, color=PINK, height=.68, ec="white", lw=.8, label="pairs that share none" if y == 0 else None)
            ax.text(a + b + 2, y, f"{a + b:.0f}" if a + b >= 1 else f"{a + b:.1f}", va="center", fontsize=7.5, color=MUTED)
        ax.set_yticks(range(len(S)), [s for _, s in S], color=INK)
        ax.set_title(f"$c={c}$", fontsize=10)
        ax.set_xlim(0, 172)
        ax.grid(axis="x", color=GRID, lw=.6)
        ax.tick_params(axis="y", length=0)
    axs[0].invert_yaxis()
    axs[1].set_xlabel("false links per graph (about 29 true links exist)")
    fig.legend(*axs[0].get_legend_handles_labels(), ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(.55, .97))
    save(fig, "e08_false_links")


def table3():
    t = T.copy()
    t["cell"] = t.apply(lambda r: f"{r.skel_f1:.2f} [{r.skel_f1_lo:.2f}, {r.skel_f1_hi:.2f}]", axis=1)
    p = t.pivot(index="method", columns=["n", "c"], values="cell")[[(n, c) for n in [5000, 1000, 20000] for c in TASKS]]
    p.columns = [f"N={n} c={c}" for n, c in p.columns]
    order = ["PC given H", "PC", "LRpS + GES"]
    p.loc[order + [m for m in p.index if m not in order]].to_csv(HERE / "table3_linear.csv")


if __name__ == "__main__":
    import sys
    PNG = sys.argv[1] if len(sys.argv) > 1 else None      # folder for PNG previews
    OUT.mkdir(exist_ok=True)
    scores(), false_links(), table3()
