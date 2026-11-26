#!/usr/bin/env python
"""Summary table, paired tests and figure for scripts/crossfit_encoders.py.

Example
-------
    python synthetic_microbiome/scripts/analyze_crossfit.py --csv synthetic_microbiome/docs/failure_modes/crossfit.csv --out synthetic_microbiome/docs/failure_modes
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

FULL = ["naive", "ivae_in", "ivae_cf2", "ivae_cf5", "lin_in", "lin_cf2", "oracle_r0.99", "oracle"]
HALF = ["naive_half", "ivae_in_half", "ivae_split", "lin_in_half", "lin_split", "oracle_half"]
LABEL = {"naive": "naive PC on X", "ivae_in": "iVAE in-sample (pipeline)", "ivae_cf2": "iVAE cross-fit K=2",
         "ivae_cf5": "iVAE cross-fit K=5", "lin_in": "linear E[H|x,u], in-sample",
         "lin_cf2": "linear E[H|x,u], cross-fit", "oracle_r0.99": "noisy oracle r=0.99", "oracle": "oracle H",
         "naive_half": "naive PC on X", "ivae_in_half": "iVAE trained on all rows",
         "ivae_split": "iVAE trained on the other half", "lin_in_half": "linear, fit on all rows",
         "lin_split": "linear, fit on the other half", "oracle_half": "oracle H"}
METRICS = ["skel_f1", "skel_precision", "skel_recall", "frac_confounded_pairs_linked", "span_r2"]


def paired(df, a, b, m):
    w = df.pivot_table(index="dataset_name", columns="method", values=m)[[a, b]].dropna()
    d = w[a] - w[b]
    p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
    return float(d.mean()), float(p), len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="synthetic_microbiome/docs/failure_modes/crossfit.csv")
    ap.add_argument("--out", default="synthetic_microbiome/docs/failure_modes")
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    df["regime"] = df.dataset_name.str.extract(r"ofat__(.+)__r\d")[0]
    out = Path(a.out)

    summ = df.groupby("method")[METRICS].mean().reindex(FULL + HALF).round(3)
    summ.insert(0, "n_datasets", df.groupby("method").size())
    summ.to_csv(out / "crossfit_summary.csv")
    print(summ.to_string())

    tests = []
    for a_, b_ in [("ivae_cf2", "ivae_in"), ("ivae_cf5", "ivae_in"), ("ivae_split", "ivae_in_half"),
                   ("lin_cf2", "lin_in"), ("lin_split", "lin_in_half"), ("ivae_in", "naive"),
                   ("lin_in", "naive"), ("lin_in", "oracle_r0.99"), ("ivae_split", "naive_half")]:
        for m in ("skel_f1", "skel_recall", "skel_precision", "frac_confounded_pairs_linked"):
            d, p, k = paired(df, a_, b_, m)
            tests.append(dict(a=a_, b=b_, metric=m, mean_diff=round(d, 4), p_wilcoxon=p, n=k))
    tests = pd.DataFrame(tests)
    tests.to_csv(out / "crossfit_tests.csv", index=False)
    print(tests.to_string())

    reg = df.pivot_table(index="regime", columns="method", values="skel_recall")[
        ["naive", "ivae_in", "ivae_cf2", "lin_in", "oracle_r0.99", "oracle", "ivae_in_half", "ivae_split"]].round(2)
    reg.to_csv(out / "crossfit_by_regime_recall.csv")
    print(reg.to_string())

    # ---- figure: recall / confounded links / F1 for the two designs
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.6), sharey="row")
    cols = {"naive": "#9aa0a6", "oracle": "#2a2a2a", "oracle_r0.99": "#6a3d9a", "ivae": "#2a78d6", "lin": "#e08e0b"}

    def colour(m):
        for key in ("naive", "oracle_r", "oracle", "ivae", "lin"):
            if m.startswith(key):
                return cols["oracle_r0.99" if key == "oracle_r" else key]

    for r, (methods, title) in enumerate(((FULL, "all n rows (stitched cross-fitting)"),
                                          (HALF, "rows of half B only (sample splitting)"))):
        g = df[df.method.isin(methods)].groupby("method")
        mean, se = g[METRICS].mean().reindex(methods), (g[METRICS].std() / np.sqrt(g.size().values[:, None])).reindex(methods)
        for c, (m, lab) in enumerate((("skel_recall", "skeleton recall"),
                                      ("frac_confounded_pairs_linked", "confounded pairs linked"),
                                      ("skel_f1", "skeleton F1"))):
            ax = axs[r, c]
            y = np.arange(len(methods))[::-1]
            ax.barh(y, mean[m], xerr=1.96 * se[m], color=[colour(x) for x in methods], height=0.65,
                    error_kw=dict(lw=0.8, capsize=2))
            for yy, v, e in zip(y, mean[m], se[m]):
                ax.text(v + 1.96 * e + 0.015, yy, f"{v:.2f}", va="center", fontsize=7)
            ax.set_yticks(y, [LABEL[x] for x in methods], fontsize=8)
            ax.set_xlim(0, 0.85)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(lab, fontsize=9)
        axs[r, 0].annotate(title.upper(), xy=(0, 1.13), xycoords="axes fraction", fontsize=9, fontweight="bold",
                           ha="right")
    fig.tight_layout(h_pad=2.5)
    fig.savefig(out / "crossfit.png", dpi=160)
    print("wrote", out / "crossfit.png")


if __name__ == "__main__":
    main()
