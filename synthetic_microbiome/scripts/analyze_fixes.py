#!/usr/bin/env python
"""Tables, paired tests and figure for scripts/fix_overconditioning.py.

Naive / oracle / noisy-oracle references for the pipeline-PC part come from the cross-fitting
study (same datasets, same PC settings): synthetic_microbiome/docs/failure_modes/crossfit.csv.

    python synthetic_microbiome/scripts/analyze_fixes.py
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # synthetic_microbiome/ (package smb)

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

P1 = ["naive", "null_noise", "null_randproj", "ivae_k3", "ivae_kPA", "ivae_k3_prune", "ivae_k5_prune", "ivae_kK", "lin_in", "oracle"]
P2 = ["sk_naive", "sk_ivae", "sk_ivae_lpo_lin", "sk_hlin", "sk_hlin_lpo", "sk_oracle_r0.99", "sk_oracle"]
P2_LPO = ["sk_naive", "sk_ivae", "sk_ivae_lpo_lin", "sk_ivae_lpo", "sk_oracle"]
LABEL = {"naive": "naive PC on X", "ivae_k3": "pipeline (k = 3)", "ivae_kPA": "k by parallel analysis",
         "ivae_k3_prune": "k = 3, single-taxon latents dropped", "ivae_k5_prune": "k = 5, single-taxon dropped",
         "ivae_kK": "k = true #H (ceiling)", "null_noise": "3 pure-noise latents (null)",
         "null_randproj": "3 random projections of X (null)", "lin_in": "linear E[H|x,u] (control)", "oracle": "oracle H",
         "sk_naive": "naive", "sk_ivae": "always condition on z (k = 3)",
         "sk_ivae_lpo_lin": "leave-pair-out z, linear", "sk_ivae_lpo": "leave-pair-out iVAE",
         "sk_oracle": "always condition on H", "sk_oracle_r0.99": "H + independent noise (r = 0.99)",
         "sk_hlin": "linear E[H|x,u]", "sk_hlin_lpo": "linear E[H|x without a,b; u]"}
M = ["skel_f1", "skel_precision", "skel_recall", "frac_confounded_pairs_linked"]


def paired(df, a, b, m):
    w = df.pivot_table(index="dataset_name", columns="method", values=m)
    if a not in w or b not in w:
        return np.nan, np.nan, 0
    w = w[[a, b]].dropna()
    d = w[a] - w[b]
    return float(d.mean()), float(wilcoxon(d).pvalue) if (d != 0).any() else 1.0, len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fix", default="synthetic_microbiome/docs/failure_modes/fix_overcond.csv")
    ap.add_argument("--lpo", default="synthetic_microbiome/docs/failure_modes/fix_lpo.csv")
    ap.add_argument("--controls", default="synthetic_microbiome/docs/failure_modes/proxy_controls.csv")
    ap.add_argument("--skeleton", default="synthetic_microbiome/docs/failure_modes/fix_skeleton.csv")
    ap.add_argument("--crossfit", default="synthetic_microbiome/docs/failure_modes/crossfit.csv")
    ap.add_argument("--out", default="synthetic_microbiome/docs/failure_modes")
    a = ap.parse_args()
    out = Path(a.out)
    fx = pd.read_csv(a.fix)
    if Path(a.skeleton).exists():
        fx = pd.concat([fx[~fx.method.str.startswith("sk_")], pd.read_csv(a.skeleton)], ignore_index=True)
    cf = pd.read_csv(a.crossfit)
    cf = cf[cf.method.isin(["naive", "oracle", "lin_in", "oracle_r0.99"]) & cf.dataset_name.isin(fx.dataset_name)]
    parts = [fx, cf]
    if Path(a.controls).exists():
        pcn = pd.read_csv(a.controls)
        parts.append(pcn.groupby(["dataset_name", "method"], as_index=False)[M].mean())
    df = pd.concat(parts, ignore_index=True)
    df["regime"] = df.dataset_name.str.extract(r"ofat__(.+)__r\d")[0]

    summ = df.groupby("method")[M + ["k_used", "span_r2", "z_from_h_r2"]].mean().reindex(P1 + P2).round(3)
    summ.insert(0, "n_datasets", df.groupby("method").size())
    print(summ.to_string())
    summ.to_csv(out / "fix_summary.csv")

    tests = []
    for x in ["ivae_kPA", "ivae_k3_prune", "ivae_k5_prune", "ivae_kK", "null_randproj"]:
        for ref in ("ivae_k3", "naive"):
            for m in ("skel_f1", "skel_recall", "frac_confounded_pairs_linked"):
                d, p, n = paired(df, x, ref, m)
                tests.append(dict(a=x, b=ref, metric=m, mean_diff=round(d, 4), p_wilcoxon=p, n=n))
    for x, ref in (("sk_ivae_lpo_lin", "sk_ivae"), ("sk_hlin_lpo", "sk_hlin"), ("sk_hlin", "sk_oracle_r0.99")):
        for m in ("skel_f1", "skel_recall", "frac_confounded_pairs_linked"):
            d, p, n = paired(df, x, ref, m)
            tests.append(dict(a=x, b=ref, metric=m, mean_diff=round(d, 4), p_wilcoxon=p, n=n))
    tests = pd.DataFrame(tests)
    tests.to_csv(out / "fix_tests.csv", index=False)
    print(tests.to_string())

    # diagnostics of the data-driven rules
    pa = fx[fx.method == "ivae_kPA"]
    print("\nparallel analysis: k_pa vs true K")
    print(pd.crosstab(pa.K, pa.k_pa))
    for kk in (3, 5):
        pr = fx[fx.method == f"ivae_k{kk}_prune"]
        print(f"prune k={kk}: mean dropped {pr.n_dropped.mean():.2f}, kept k {pr.k_used.mean():.2f}; "
              f"dropped latents' R2 on H {pr.dropped_mean_h_r2.mean():.3f}; kept {pr.kept_mean_h_r2.mean():.3f}")
        print(pd.crosstab(pr.K, pr.k_used))

    reg = df.pivot_table(index="regime", columns="method", values="skel_f1")[
        ["naive", "ivae_k3", "ivae_kPA", "ivae_k3_prune", "ivae_k5_prune", "ivae_kK", "oracle"]].round(2)
    reg.to_csv(out / "fix_by_regime_f1.csv")
    print(reg.to_string())

    # LPO subset
    if Path(a.lpo).exists():
        lp = pd.read_csv(a.lpo)
        lp["regime"] = lp.dataset_name.str.extract(r"ofat__(.+)__r\d")[0]
        ls = lp.groupby("method")[M].mean().reindex(P2_LPO).round(3)
        ls.insert(0, "n_datasets", lp.groupby("method").size())
        print("\nleave-pair-out subset\n", ls.to_string())
        ls.to_csv(out / "fix_lpo_summary.csv")
        print(lp.pivot_table(index="regime", columns="method", values="frac_confounded_pairs_linked")[P2_LPO].round(2))

    # ---- figure
    has_lpo = df.method.isin(P2).any()
    fig, axs = plt.subplots(2 if has_lpo else 1, 3, figsize=(13, 6.8 if has_lpo else 3.6), squeeze=False)
    col = {"naive": "#9aa0a6", "oracle": "#2a2a2a", "lin": "#e08e0b", "kK": "#6a3d9a"}

    def colour(m):
        if m.startswith("null"):
            return "#c9b18a"
        if "naive" in m:
            return col["naive"]
        if "oracle_r" in m:
            return "#6a3d9a"
        if "oracle" in m:
            return col["oracle"]
        if m.startswith("lin") or "hlin" in m:
            return col["lin"]
        if m.endswith("kK"):
            return col["kK"]
        return "#2a78d6" if m in ("ivae_k3", "sk_ivae") else "#5fa8e8"

    rows = [(df, P1, "PIPELINE PC (augmented, 248 DAGs)")]
    if has_lpo:
        sk = df[df.method.isin(P2)]
        rows.append((sk, P2, f"ALWAYS-CONDITION SKELETON PC ({sk.dataset_name.nunique()} DAGs)"))
    for r, (d, methods, title) in enumerate(rows):
        g = d[d.method.isin(methods)].groupby("method")
        mean = g[M].mean().reindex(methods)
        se = (g[M].std() / np.sqrt(g.size().reindex(methods).values[:, None])).reindex(methods)
        for c, (m, lab) in enumerate((("skel_recall", "skeleton recall"),
                                      ("frac_confounded_pairs_linked", "confounded pairs linked"),
                                      ("skel_f1", "skeleton F1"))):
            ax = axs[r, c]
            y = np.arange(len(methods))[::-1]
            ax.barh(y, mean[m], xerr=1.96 * se[m], color=[colour(x) for x in methods], height=0.65,
                    error_kw=dict(lw=0.8, capsize=2))
            for yy, v, e in zip(y, mean[m], se[m]):
                ax.text(v + 1.96 * e + 0.015, yy, f"{v:.2f}", va="center", fontsize=7)
            ax.set_yticks(y, [LABEL[x] for x in methods] if c == 0 else [], fontsize=8)
            ax.set_xlim(0, 1.05)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(lab, fontsize=9)
        axs[r, 0].annotate(title, xy=(0, 1.13), xycoords="axes fraction", fontsize=9, fontweight="bold", ha="right")
    fig.tight_layout(h_pad=2.5)
    fig.savefig(out / "fix_overcond.png", dpi=160)
    print("wrote", out / "fix_overcond.png")

    # ---- frontier: recall vs confounded links, every conditioning variable, both PC designs
    pts = df.groupby("method")[["skel_recall", "frac_confounded_pairs_linked"]].mean()
    if Path(a.lpo).exists():
        lpm = lp[lp.method == "sk_ivae_lpo"]
        if len(lpm):
            # put the subset result on the full-corpus scale: shift by the subset-vs-full offset of sk_ivae_lpo_lin
            off = (df[df.method == "sk_ivae_lpo_lin"].set_index("dataset_name").loc[lpm.dataset_name.unique()]
                   [["skel_recall", "frac_confounded_pairs_linked"]].mean())
            pts.loc["sk_ivae_lpo"] = (lpm[["skel_recall", "frac_confounded_pairs_linked"]].mean()
                                      - lp[lp.method == "sk_ivae_lpo_lin"][["skel_recall", "frac_confounded_pairs_linked"]].mean()
                                      + pts.loc["sk_ivae_lpo_lin"]) if len(off) else pts.loc["sk_ivae_lpo_lin"]
    show = {  # method -> (label, colour, marker, label offset)
        "naive": ("naive PC (= 3 pure-noise latents)", "#9aa0a6", "o", (6, 4)),
        "null_randproj": ("3 random projections of X", "#c9b18a", "o", (6, 4)),
        "ivae_k3": ("iVAE pipeline; k by PA, true k, pruning\nall within 0.04 of it", "#2a78d6", "o", (8, -22)),
        "ivae_kPA": (None, "#5fa8e8", "o", None), "ivae_kK": (None, "#5fa8e8", "o", None),
        "ivae_k3_prune": (None, "#5fa8e8", "o", None), "ivae_k5_prune": (None, "#5fa8e8", "o", None),
        "lin_in": ("linear E[H|x,u]", "#e08e0b", "o", (6, 4)),
        "oracle_r0.99": ("H + independent noise, r = 0.99", "#6a3d9a", "o", (6, -12)),
        "oracle": ("oracle H", "#2a2a2a", "o", (6, 4)),
        "sk_ivae": ("iVAE z", "#2a78d6", "s", (6, -12)),
        "sk_hlin": ("linear E[H|x,u]", "#e08e0b", "s", (6, 4)),
        "sk_ivae_lpo_lin": ("leave-pair-out z (linear)", "#2a78d6", "s", (6, -12)),
        "sk_ivae_lpo": ("leave-pair-out iVAE (subset)", "#2a78d6", "s", (6, -12)),
        "sk_hlin_lpo": ("leave-pair-out linear E[H|x,u]", "#e08e0b", "s", (6, 4)),
        "sk_oracle_r0.99": ("H + independent noise, r = 0.99", "#6a3d9a", "s", (6, 4)),
        "sk_oracle": ("H", "#2a2a2a", "s", (-12, 6)),
    }
    fig, ax = plt.subplots(figsize=(9, 6.2))
    for m, (lab, c, mk, off) in show.items():
        if m not in pts.index:
            continue
        r = pts.loc[m]
        ax.scatter(r.frac_confounded_pairs_linked, r.skel_recall, s=70, c=c, marker=mk, edgecolor="white", zorder=3)
        if lab:
            ax.annotate(lab, (r.frac_confounded_pairs_linked, r.skel_recall), fontsize=7.5, xytext=off,
                        textcoords="offset points", ha="right" if off[0] < 0 else "left")
    ax.scatter([], [], marker="o", c="#777777", label="pipeline PC: latents are optional nodes")
    ax.scatter([], [], marker="s", c="#777777", label="PC that always conditions on the latents")
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    ax.set_xlabel("confounded pairs linked  (right = more deconfounding)")
    ax.set_ylabel("skeleton recall  (up = fewer true edges lost)")
    ax.set_title("Deconfounding vs. lost true edges (means over 248 DAGs, linear OFAT regimes, alpha = 0.01)",
                 fontsize=9)
    ax.invert_xaxis()
    ax.set_xlim(0.9, -0.05)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "fix_frontier.png", dpi=160)
    print("wrote", out / "fix_frontier.png")


if __name__ == "__main__":
    main()
