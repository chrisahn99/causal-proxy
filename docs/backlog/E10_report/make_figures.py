"""Charts and the 'no proxy' rows of Table 3 for the E10 report.   python docs/backlog/E10_report/make_figures.py [folder for PNG previews]"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
OUT, E10 = HERE / "figures", HERE.parent / "E10"
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
PURPLE, PINK = "#4a3aa7", "#e87ba4"
plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "axes.edgecolor": MUTED, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "pdf.fonttype": 42, "axes.axisbelow": True})
CELLS = [(4, 1000), (4, 5000), (10, 1000), (10, 5000)]
R = pd.read_csv(E10 / "regime.csv").set_index(["c", "n", "method"])
C = pd.read_csv(E10 / "context.csv").set_index(["c", "n", "method"])
M = pd.read_csv(E10 / "marks.csv").set_index(["c", "n", "method"])
PNG = sys.argv[1] if len(sys.argv) > 1 else None


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    if PNG:
        fig.savefig(f"{PNG}/{name}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def title(c, n):
    return f"$c={c}$, {n:,} rows"


def scores():
    rows = [("PC given H", "true sun given", INK), ("LRpS + GES", "LRpS + GES", AQUA), ("PC", "PC", MUTED),
            ("FCI", "FCI", BLUE), ("JCI-FCI", "JCI-FCI", BLUE), ("GES", "GES", ORANGE)]
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.4), sharey=True)
    for ax, (c, n) in zip(axs, CELLS):
        ax.axvline(C.loc[(c, n, "PC"), "skel_f1"], color=MUTED, lw=.9, ls=(0, (3, 3)), zorder=1)
        for y, (m, _, col) in enumerate(rows):
            h = (R if m in ("FCI", "JCI-FCI", "GES") else C).loc[(c, n, m)]
            if pd.isna(h.skel_f1):
                ax.text(.22, y, "not run", va="center", fontsize=8, color=MUTED, style="italic")
                continue
            ax.plot([h.skel_f1_lo, h.skel_f1_hi], [y, y], color=col, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(h.skel_f1, y, "o", color=col, ms=7, mec="white", mew=1, zorder=4)
            if m in ("FCI", "JCI-FCI"):
                ax.plot(h.proj_f1, y, "o", color="white", ms=5, mec=col, mew=1.2, zorder=3)
            if m == "FCI" and h.finished < 10:
                ax.text(1.0, y, f"{int(h.finished)} of 10", va="center", ha="right", fontsize=7.5, color=MUTED)
        ax.set_title(title(c, n), fontsize=9)
        ax.set_yticks(range(len(rows)), [r[1] for r in rows], color=INK)
        ax.set_xlim(.2, 1.02), ax.set_xticks([.2, .4, .6, .8, 1])
        ax.tick_params(axis="y", length=0), ax.grid(axis="x", color=GRID, lw=.6)
    axs[0].set_ylim(len(rows) - .4, -.6)
    fig.supxlabel("F1 (higher is better)", fontsize=9, y=-.04)
    key = [plt.Line2D([], [], marker="o", lw=2, color=INK, ms=7, mec="white", label="official score, 95 % interval"),
           plt.Line2D([], [], marker="o", ls="", color="white", mec=BLUE, mew=1.2, ms=5, label="if <-> counted as a link"),
           plt.Line2D([], [], color=MUTED, lw=.9, ls=(0, (3, 3)), label="PC")]
    fig.legend(handles=key, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(.5, .97))
    save(fig, "e10_scores")


def mistakes():
    fig, axs = plt.subplots(2, 4, figsize=(7.4, 3.5), sharey=True, gridspec_kw=dict(hspace=.75), sharex="row")
    ms = ["PC", "JCI-FCI", "GES"]
    for k, (c, n) in enumerate(CELLS):
        a, b = axs[0, k], axs[1, k]
        for y, m in enumerate(ms):
            h = (C if m == "PC" else R).loc[(c, n, m)]
            if pd.isna(h.skel_f1):
                for ax in (a, b):
                    ax.text(1, y, "not run", va="center", fontsize=8, color=MUTED, style="italic")
                continue
            q = M.loc[(c, n, "JCI-FCI")]
            bid = q.bidirected_T if m == "JCI-FCI" else 0
            found = q.pairs_T - h.T_missed
            x = 0
            for v, col, lab in ((found, AQUA, "found"), (bid, ORANGE, "wrongly marked <->"), (h.T_missed - bid, "#c9c9c9", "not seen")):
                a.barh(y, v, left=x, color=col, height=.66, ec="white", lw=.8, label=lab if (y, k) == (1, 0) else None)
                x += v
            a.text(found / 2, y, f"{found:.0f}", ha="center", va="center", fontsize=7.5, color="white")
            b.barh(y, h.C_linked, color=PURPLE, height=.66, ec="white", lw=.8, label="share a hidden cause" if (y, k) == (0, 0) else None)
            b.barh(y, h.O_linked, left=h.C_linked, color=PINK, height=.66, ec="white", lw=.8, label="share none" if (y, k) == (0, 0) else None)
            b.text(h.false_links + 2, y, f"{h.false_links:.0f}", va="center", fontsize=7.5, color=MUTED)
        a.set_title(title(c, n), fontsize=9)
        for ax in (a, b):
            ax.set_yticks(range(3), ms, color=INK), ax.tick_params(axis="y", length=0), ax.grid(axis="x", color=GRID, lw=.6)
        b.set_xlim(0, 100)
    axs[0, 0].set_ylim(2.5, -.5)
    fig.text(.51, .475, "real links (about 29 exist)", ha="center"), fig.text(.51, 0, "false links drawn", ha="center")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(.51, .955))
    fig.legend(*axs[1, 0].get_legend_handles_labels(), ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(.51, -.02))
    save(fig, "e10_mistakes")


def table3():
    """The three E10 rows, with what is missing said in words. Same layout as E08_report/table3_linear.csv, 10 worlds."""
    out = {}
    for m in ("FCI", "JCI-FCI", "GES"):
        for c, n in CELLS:
            h = R.loc[(c, n, m)]
            s = h.status if pd.isna(h.skel_f1) else f"{h.skel_f1:.2f} [{h.skel_f1_lo:.2f}, {h.skel_f1_hi:.2f}]"
            out.setdefault(m, {})[f"N={n} c={c}"] = s + (f" ({int(h.finished)} of 10 finished)" if 0 < h.finished < 10 else "")
    t = pd.DataFrame(out).T[[f"N={n} c={c}" for n in (5000, 1000) for c in (4, 10)]]
    for n in (5000, 1000):
        t[f"N={n} c=18"] = "not run (c = 18 is not in the config)"
    t.rename_axis("method").to_csv(HERE / "table3_no_proxy.csv")
    print(t.to_string())


OUT.mkdir(exist_ok=True)
scores(), mistakes(), table3()
