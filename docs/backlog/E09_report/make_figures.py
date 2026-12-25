"""Charts and the joint table of the E09 report.   python docs/backlog/E09_report/make_figures.py [folder for PNG previews]"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
OUT = HERE / "figures"
PNG = sys.argv[1] if len(sys.argv) > 1 else None
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
PURPLE, PINK, GREY = "#4a3aa7", "#e87ba4", "#b5b5b5"
plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "axes.edgecolor": MUTED, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "pdf.fonttype": 42, "axes.axisbelow": True})
TASKS = {4: "E09a", 10: "E09b", 18: "E09c"}
T = pd.concat([pd.read_csv(HERE.parent / t / "regime.csv").assign(c=c) for c, t in TASKS.items()])
ENC = {"pca": "PCA", "fa": "factor analysis", "vae": "VAE", "ivae": "iVAE"}
ROWS = [("PC given H", "true sun given", INK), ("PC", "no proxy", MUTED)] \
    + [(f"{k} hidden", f"{v}, pair hidden", BLUE) for k, v in ENC.items()] \
    + [(f"{k} full", f"{v}, sees all", ORANGE) for k, v in ENC.items()]


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    if PNG:
        fig.savefig(f"{PNG}/{name}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def axes(height):
    fig, axs = plt.subplots(1, 3, figsize=(7.4, height), sharex=True, sharey=True)
    for ax, (c, t) in zip(axs, TASKS.items()):
        ax.set_title(f"$c={c}$ ({t})", fontsize=10)
        ax.set_yticks(range(len(ROWS)), [r[1] for r in ROWS], color=INK)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, lw=.6)
    axs[0].set_ylim(len(ROWS) - .4, -.6)
    return fig, axs


def scores():
    fig, axs = axes(3.1)
    for ax, c in zip(axs, TASKS):
        h = {t: T[(T.c == c) & (T.test == t)].set_index("method") for t in ("gcm", "fisherz")}
        ax.axvline(h["gcm"].skel_f1["PC"], color=MUTED, lw=.9, ls=(0, (3, 3)), zorder=1)
        for y, (m, _, col) in enumerate(ROWS):
            g, f = h["gcm"].loc[m], h["fisherz"].loc[m]
            ax.plot([g.skel_f1_lo, g.skel_f1_hi], [y - .13] * 2, color=col, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(g.skel_f1, y - .13, "o", color=col, ms=7, mec="white", mew=1, zorder=4)
            ax.plot(f.skel_f1, y + .2, "o", color="white", ms=5, mec=col, mew=1.2, zorder=3)
        ax.set_xlim(.2, 1), ax.set_xticks([.2, .4, .6, .8, 1])
    axs[1].set_xlabel("F1 (higher is better)")
    key = [plt.Line2D([], [], marker="o", ls="-", lw=2, color=INK, ms=7, mec="white", label="curve-aware test (GCM), 95 % interval"),
           plt.Line2D([], [], marker="o", ls="", color="white", mec=INK, mew=1.2, ms=5, label="straight-line test (Fisher-z)"),
           plt.Line2D([], [], color=MUTED, lw=.9, ls=(0, (3, 3)), label="no proxy, GCM")]
    fig.legend(handles=key, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(.5, .97))
    save(fig, "e09_scores")


def mistakes():
    fig, axs = axes(3.1)
    parts = [("missed", GREY, "real links missed"), ("C_linked", PURPLE, "false links, pair shares a hidden cause"),
             ("O_linked", PINK, "false links, pair shares none")]
    for ax, c in zip(axs, TASKS):
        h = T[(T.c == c) & (T.test == "gcm")].set_index("method")
        for y, (m, _, _) in enumerate(ROWS):
            v = dict(missed=h.missed[m], C_linked=h.C_linked[m], O_linked=h.O_linked[m])
            left = 0
            for k, col, lab in parts:
                ax.barh(y, v[k], left=left, color=col, height=.66, ec="white", lw=1, label=lab if y == 0 else None)
                left += v[k]
            ax.text(left + 1.2, y, f"{left:.0f}", va="center", fontsize=7.5, color=MUTED)
        ax.set_xlim(0, 80)
    axs[1].set_xlabel("mistakes per graph, GCM (average of 20 worlds)")
    fig.legend(*axs[0].get_legend_handles_labels(), ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(.5, .97))
    save(fig, "e09_mistakes")


def table3():
    t = T.copy()
    t["cell"] = t.apply(lambda r: f"{r.skel_f1:.2f} [{r.skel_f1_lo:.2f}, {r.skel_f1_hi:.2f}]", axis=1)
    p = t.pivot(index="method", columns=["test", "c"], values="cell")[[(k, c) for k in ("gcm", "fisherz") for c in TASKS]]
    p.columns = [f"{k} c={c}" for k, c in p.columns]
    p.loc[[r[0] for r in ROWS]].to_csv(HERE / "table3_nonlinear.csv")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    scores(), mistakes(), table3()
