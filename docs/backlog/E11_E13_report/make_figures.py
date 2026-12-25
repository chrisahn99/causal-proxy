"""Charts and the CAM-UV row of Table 3.   python docs/backlog/E11_E13_report/make_figures.py [folder for PNG previews]"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
OUT, E11, E13 = HERE / "figures", HERE.parent / "E11", HERE.parent / "E13"
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
PURPLE, PINK = "#4a3aa7", "#e87ba4"
plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "axes.edgecolor": MUTED, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "pdf.fonttype": 42, "axes.axisbelow": True})
PNG = sys.argv[1] if len(sys.argv) > 1 else None
R = pd.read_csv(E11 / "regime.csv").set_index("c")
C = pd.read_csv(E11 / "context.csv").set_index(["c", "method"])
W = pd.read_csv(E13 / "regime.csv").set_index(["proxy", "correction", "k"])
Y = pd.read_csv(E13 / "why.csv").set_index(["proxy", "k"])
PC13 = W.loc[("PC, no proxy", "as trained", 0), "skel_f1"]
ENC = {"pca": "PCA", "fa": "FA", "ivae": "iVAE"}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    if PNG:
        fig.savefig(f"{PNG}/{name}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def e11():
    rows = [("PC given H", "true sun given", INK), ("PC", "PC, ignores the sun", MUTED), ("iVAE hidden, as trained", "iVAE, pair hidden", AQUA),
            ("iVAE full, as trained", "iVAE, sees all", ORANGE), ("CAM-UV", "CAM-UV", BLUE)]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.2), sharey=True)
    for ax, c in zip(axs, (4, 10, 18)):
        ax.axvline(C.loc[(c, "PC"), "skel_f1"], color=MUTED, lw=.9, ls=(0, (3, 3)), zorder=1)
        for y, (m, _, col) in enumerate(rows):
            h = R.loc[c] if m == "CAM-UV" else C.loc[(c, m)]
            ax.plot([h.skel_f1_lo, h.skel_f1_hi], [y, y], color=col, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(h.skel_f1, y, "o", color=col, ms=7, mec="white", mew=1, zorder=4)
            if m == "CAM-UV":
                ax.plot(h.lenient_f1, y, "o", color="white", ms=5, mec=col, mew=1.2, zorder=3 if c == 4 else 5)
        ax.set_title(f"$c={c}$", fontsize=9)
        ax.set_yticks(range(len(rows)), [r[1] for r in rows], color=INK)
        ax.set_xlim(.2, 1.0), ax.set_xticks([.2, .4, .6, .8, 1])
        ax.tick_params(axis="y", length=0), ax.grid(axis="x", color=GRID, lw=.6)
    axs[0].set_ylim(len(rows) - .5, -.5)
    fig.supxlabel("F1 (higher is better)", fontsize=9, y=-.06)
    key = [plt.Line2D([], [], marker="o", lw=2, color=INK, ms=7, mec="white", label="official score, 95 % interval"),
           plt.Line2D([], [], marker="o", ls="", color="white", mec=BLUE, mew=1.2, ms=5, label="if marked pairs counted as links"),
           plt.Line2D([], [], color=MUTED, lw=.9, ls=(0, (3, 3)), label="PC")]
    fig.legend(handles=key, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(.5, .97))
    save(fig, "e11_scores")


def e13():
    st = [("as trained", INK, "-", "o"), ("variance", BLUE, "-", "s"), ("calibrated", PINK, "-", "^"), ("half", AQUA, "-", "D")]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.1), sharex=True, sharey=True, gridspec_kw=dict(hspace=.3))
    for i, inp in enumerate(("full", "hidden")):
        for j, (e, nm) in enumerate(ENC.items()):
            ax = axs[i, j]
            ax.axhline(PC13, color=MUTED, lw=.9, ls=(0, (3, 3)), zorder=1)
            for n, (cor, col, ls, mk) in enumerate(st):
                if (f"{e} {inp}", cor, 3) not in W.index:
                    continue
                h = W.loc[(f"{e} {inp}", cor)].loc[[2, 3, 5]]
                x = [v + .05 * (n - 1.5) for v in h.index]
                ax.vlines(x, h.skel_f1_lo, h.skel_f1_hi, color=col, lw=1, alpha=.5)
                ax.plot(x, h.skel_f1, color=col, ls=ls, marker=mk, ms=4.5, mec="white", mew=.6, lw=1.6, label={"variance": "+ missing spread", "calibrated": "+ calibrated rule", "half": "+ half payment"}.get(cor, cor))
            ax.set_title(f"{nm}, {'sees all' if inp == 'full' else 'pair hidden'}", fontsize=9)
            ax.set_xticks([2, 3, 5], ["2", "3\n(true)", "5"]), ax.set_ylim(.1, .55), ax.grid(axis="y", color=GRID, lw=.6)
        axs[i, 0].set_ylabel("F1")
    fig.supxlabel("number of hidden causes given to the encoder", fontsize=9, y=-.03)
    h, l = axs[1, 0].get_legend_handles_labels()
    fig.legend(h + [plt.Line2D([], [], color=MUTED, lw=.9, ls=(0, (3, 3)))], l + ["PC, no proxy"], ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(.5, .93))
    save(fig, "e13_k")


def why():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.1), gridspec_kw=dict(wspace=.38))
    col = dict(pca=PURPLE, fa=ORANGE, ivae=BLUE)
    for ax, k, t in zip(axs, ("span_r2_pair", "leak_nonadj", "skel_f1"), ("How well the sun is guessed", "How much the pair leaks in", "Score of the graph (F1)")):
        for e, nm in ENC.items():
            for inp, ls in (("full", "-"), ("hidden", (0, (2, 2)))):
                v = [(W.loc[(f"{e} {inp}", "as trained", q)] if k == "skel_f1" else Y.loc[(f"{e} {inp}", q)])[k] for q in (2, 3, 5)]
                ax.plot([2, 3, 5], v, color=col[e], ls=ls, marker="o", ms=4, mec="white", mew=.6, lw=1.6, label=f"{nm}, {'sees all' if inp == 'full' else 'pair hidden'}")
        ax.set_title(t, fontsize=9), ax.set_xticks([2, 3, 5], ["2", "3\n(true)", "5"]), ax.set_ylim(0), ax.grid(axis="y", color=GRID, lw=.6)
    fig.supxlabel("number of hidden causes given to the encoder", fontsize=9, y=-.13)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(.5, .98))
    save(fig, "e13_why")


def table3():
    """The CAM-UV row, same layout as E09_report/table3_nonlinear.csv. CAM-UV uses its own test (HSIC); 10 worlds."""
    r = {f"N=1000 c={c}": f"{h.skel_f1:.2f} [{h.skel_f1_lo:.2f}, {h.skel_f1_hi:.2f}]" for c, h in R.iterrows()}
    t = pd.DataFrame([dict(method="CAM-UV", test="HSIC (its own)", worlds=10, **r)])
    t.to_csv(HERE / "table3_camuv.csv", index=False)
    print(t.to_string())


OUT.mkdir(exist_ok=True)
e11(), e13(), why(), table3()
