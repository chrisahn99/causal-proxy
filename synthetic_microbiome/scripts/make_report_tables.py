#!/usr/bin/env python
"""LaTeX tables for synthetic_microbiome/docs/report/failure_modes_report.tex (from synthetic_microbiome/docs/failure_modes/*.csv)."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # synthetic_microbiome/ (package smb)

import argparse
from pathlib import Path

import pandas as pd

METHODS = {"naive PC on X": "naive", "VAE, no u, k=3": "VAE", "iVAE, oracle u, k=3": "iVAE",
           "oracle PC on [X,H]": "oracle"}
METRICS = [("skel_f1", "F1"), ("skel_recall", "recall"), ("frac_confounded_pairs_linked", "conf."),
           ("mcc", "MCC"), ("span_r2", "$R^2_{span}$")]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--figs", default="synthetic_microbiome/docs/failure_modes")
    a = p.parse_args()
    t = pd.read_csv(Path(a.figs) / "ofat_table.csv")
    t = t[t.method.isin(METHODS)]
    t["m"] = t.method.map(METHODS)
    cols = []
    for metric, lab in METRICS[:3]:
        for m in METHODS.values():
            cols.append((metric, m, f"{lab} {m}"))
    for metric, lab in METRICS[3:]:
        for m in ("VAE", "iVAE"):
            cols.append((metric, m, f"{lab} {m}"))
    piv = t.pivot_table(index=["factor", "level"], columns="m", values=[c[0] for c in METRICS])
    lines = [r"{\scriptsize\setlength{\tabcolsep}{2.5pt}",
             r"\begin{longtable}{@{}ll" + "r" * len(cols) + "@{}}", r"\toprule",
             r"& & \multicolumn{4}{c}{skeleton F1} & \multicolumn{4}{c}{recall} & \multicolumn{4}{c}{confounded linked}"
             r" & \multicolumn{2}{c}{MCC} & \multicolumn{2}{c}{subspace $R^2$}\\",
             r"factor & level & " + " & ".join(c[1] for c in cols) + r"\\ \midrule \endhead"]
    for (f, lev), row in piv.iterrows():
        vals = [row.get((c[0], c[1]), float("nan")) for c in cols]
        cells = ["--" if pd.isna(v) else f"{v:.2f}" for v in vals]
        lines.append(f"{f.replace('_', ' ')} & {lev.replace('_', ' ')} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{longtable}}"]
    out = Path("synthetic_microbiome/docs/report/ofat_table.tex")
    out.write_text("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
