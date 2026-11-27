"""Figures for the RQ4 report, from the tables written by rq4_analysis.py / rq4_calibration_analysis.py."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
FAM_ORDER = ["spectrum", "edge growth", "encoder gap", "graph change", "copy", "factorization", "u-X", "ELBO",
             "seed stability", "baseline", "truth"]
FAM_COL = {f: PAL[i % len(PAL)] for i, f in enumerate(FAM_ORDER[:8])}
FAM_COL.update({"seed stability": "#6b6a64", "baseline": "#9a988f", "truth": "#0b0b0b"})
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.edgecolor": "#9a988f",
                     "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight"})


def forest(v: pd.DataFrame, path: Path, title: str, top: int = 30):
    v = v.copy()
    v["absrho"] = v.spearman.abs()
    v = v.sort_values("absrho", ascending=True).tail(top)
    fig, axes = plt.subplots(1, 2, figsize=(9, 0.22 * len(v) + 1.2), sharey=True)
    y = np.arange(len(v))
    for ax, (m, lo, hi, ref, lab) in zip(axes, [("spearman", "rho_lo", "rho_hi", 0, "Spearman ρ with gain in F1"),
                                               ("auroc", "auroc_lo", "auroc_hi", 0.5, "AUROC for gain > 0")]):
        cols = [FAM_COL.get(f, "#52514e") for f in v.family]
        ax.hlines(y, v[lo], v[hi], color=cols, lw=2)
        ax.scatter(v[m], y, color=cols, s=18, zorder=3, edgecolor="white", linewidth=0.8)
        ax.axvline(ref, color="#52514e", lw=0.8)
        ax.set_xlabel(lab)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{s}  [{f}]" for s, f in zip(v.signal, v.family)])
    fig.suptitle(title, fontsize=10)
    fig.savefig(path)
    plt.close(fig)


def gain_landscape(run_csv: Path, path: Path):
    sys.path.insert(0, str(ROOT / "scripts" / "rq4"))
    from rq4_analysis import load
    df = load(run_csv.parent)
    sub = df[(df.variant != "ins_s1") & (df.kind != "none")]
    groups = [("noisy_oracle", "ins", "pc_always"), ("pca", "ins", "pc_always"), ("pca", "lpo", "pc_always"),
              ("ivae", "ins", "pc_always"), ("ivae", "lpo", "pc_always"), ("vae", "ins", "pc_always"),
              ("pca", "ins", "pc_nodes"), ("ivae", "ins", "pc_nodes")]
    fams = ["linear", "additive", "mlp"]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    w = 0.26
    for fi, fam in enumerate(fams):
        data = [sub[(sub.kind == k) & (sub.variant == v) & (sub.learner == l) & (sub.mechanism == fam)].gain_proj_f1.dropna()
                for k, v, l in groups]
        pos = np.arange(len(groups)) + (fi - 1) * w
        bp = ax.boxplot(data, positions=pos, widths=w * 0.85, patch_artist=True, showfliers=False,
                        medianprops=dict(color="white", lw=1.5), whiskerprops=dict(color=PAL[fi]),
                        capprops=dict(color=PAL[fi]))
        for b in bp["boxes"]:
            b.set(facecolor=PAL[fi], edgecolor=PAL[fi])
        ax.plot([], [], color=PAL[fi], lw=6, label=fam)
    ax.axhline(0, color="#52514e", lw=0.8)
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels([f"{k}\n{v}\n{l}" for k, v, l in groups], fontsize=7)
    ax.set_ylabel("gain in skeleton F1 over naive PC")
    ax.legend(title="mechanism", fontsize=7, frameon=False)
    fig.savefig(path)
    plt.close(fig)


def transfer_heat(tr: pd.DataFrame, signals, path: Path):
    t = tr[tr.signal.isin(signals)].copy()
    t["pair"] = t.train.str[:3] + "→" + t.test.str[:3]
    piv = t.pivot_table(index="signal", columns="pair", values="test_bacc").reindex(signals)
    fig, ax = plt.subplots(figsize=(0.55 * piv.shape[1] + 2.5, 0.3 * len(piv) + 1))
    im = ax.imshow(piv.to_numpy(), cmap="Blues", vmin=0.5, vmax=0.9, aspect="auto")
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels(piv.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(piv)))
    ax.set_yticklabels(piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = piv.iat[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if val > 0.75 else "#0b0b0b")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="balanced accuracy on test family\n(sign + threshold fixed on train family)")
    fig.savefig(path)
    plt.close(fig)


def reliability(rel: pd.DataFrame, path: Path, title: str):
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ax.plot([0, 1], [0, 1], color="#9a988f", lw=0.8, ls="--")
    ax.plot(rel.p_mean, rel.y_rate, marker="o", color=PAL[0], lw=2, ms=5)
    ax.set_xlabel("predicted P(gain > 0)")
    ax.set_ylabel("observed frequency of gain > 0")
    ax.set_title(title, fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.savefig(path)
    plt.close(fig)


def main(out="docs/rq4/iter1", run="results/proxy/rq4_main"):
    out = ROOT / out
    fig = out / "fig"
    fig.mkdir(exist_ok=True)
    if (ROOT / run / "runs.csv").exists():
        gain_landscape(ROOT / run / "runs.csv", fig / "gain_landscape.png")
    for unit in ("ins_pc_always", "ins_pc_nodes", "lpo_pc_always", "all_pc_always"):
        f = out / f"validity_{unit}.csv"
        if f.exists():
            forest(pd.read_csv(f), fig / f"forest_{unit}.png", f"Predictive validity, {unit} (95% cluster-bootstrap CI)")
    f = out / "transfer_ins_pc_always.csv"
    if f.exists():
        tr = pd.read_csv(f)
        v = pd.read_csv(out / "validity_ins_pc_always.csv")
        v = v[v.family != "truth"].assign(a=lambda x: (x.auroc - 0.5).abs()).sort_values("a", ascending=False)
        transfer_heat(tr, list(v.signal.head(14)) + ["span_r2", "leak_edges"], fig / "transfer_ins_pc_always.png")
    for m in ("logit", "gbm"):
        f = out / f"reliability_{m}.csv"
        if f.exists():
            reliability(pd.read_csv(f), fig / f"reliability_{m}.png", f"LOFO combined ({m})")




def within_contrast(out: Path, path: Path):
    a = pd.read_csv(out / "within_world_ins_pc_always.csv").set_index("signal")
    b = pd.read_csv(out / "within_world_noisy_oracle.csv").set_index("signal")
    sig = ["spec_excess", "pspec_top1", "spec_pr", "eg_slope", "g_frac_removed", "g_added", "span_r2"]
    sig = [s for s in sig if s in a.index and s in b.index]
    fig, ax = plt.subplots(figsize=(6.2, 3))
    y = np.arange(len(sig))
    for i, (t, lab) in enumerate([(b, "noisy oracle (M1 only)"), (a, "PCA / VAE / iVAE, in-sample (M1 + M2)")]):
        ax.barh(y + (0.2 if i == 0 else -0.2), t.loc[sig, "mean_rho"], height=0.38, xerr=1.96 * t.loc[sig, "se"],
                color=PAL[i], label=lab, error_kw=dict(ecolor="#52514e", lw=0.8))
    ax.axvline(0, color="#52514e", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(sig)
    ax.set_xlabel("mean within-world Spearman ρ with gain in F1 (± 1.96 se)")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def calibration(out: Path, path: Path):
    f = pd.read_csv(out / "calib_false_positive.csv")
    rules = [c for c in f.columns if "(" in c or "null" in c]
    rules = [r for r in rules if r != "graph-aware null, z > 3"]
    g = f.groupby("world")[rules].mean().T
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    y = np.arange(len(rules))
    for i, w in enumerate(g.columns):
        ax.barh(y + (0.2 if i == 0 else -0.2), g[w], height=0.38, color=PAL[i], label=w)
    ax.axvline(0.05, color="#52514e", lw=0.8, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(rules)
    ax.set_xlabel("false-positive rate (no confounding left), nominal 0.05")
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(path)
    plt.close(fig)


def selection(out: Path, path: Path):
    s = pd.read_csv(out / "select_summary.csv", index_col=0)
    keep = ["best_or_naive", "model_or_naive", "naive", "best", "by_g_added", "model", "by_eg_slope", "true_u_k_q",
            "random", "by_spec_excess", "oracle_span", "true_u_elbo"]
    s = s.loc[[k for k in keep if k in s.index]][::-1]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    cols = ["#9a988f" if k in ("best_or_naive", "best", "oracle_span") else PAL[0] for k in s.index]
    ax.barh(np.arange(len(s)), s.mean_f1, xerr=1.96 * s.se, color=cols, error_kw=dict(ecolor="#52514e", lw=0.8))
    ax.set_yticks(np.arange(len(s)))
    ax.set_yticklabels(s.index)
    ax.set_xlabel("mean skeleton F1 of the chosen graph (50 worlds)")
    ax.set_xlim(0.3, 0.7)
    fig.savefig(path)
    plt.close(fig)


def extra(out="docs/rq4/iter1"):
    out = ROOT / out
    fig = out / "fig"
    within_contrast(out, fig / "within_world_contrast.png")
    calibration(out, fig / "calibration_fpr.png")
    if (out / "select_summary.csv").exists():
        selection(out, fig / "selection.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
    extra(*sys.argv[1:2])
