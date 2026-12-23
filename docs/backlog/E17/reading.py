"""Apply READING_RULE.md to E17.

    PYTHONPATH=src python docs/backlog/E17/reading.py

Writes matched.csv (every tolerance, by c and by kind of pair), composition.csv (which encoders match), leak_scale.csv
(scores of the encoders), closeness.csv (graph distance as the match gets tighter) and yardstick.csv (mirror images, from
the 22 Dec study and E01, when their raw output is there).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from cei_ivae.proxy.signed_analysis import boot
from cei_ivae.proxy.signed_study import load_tables

ROOT, OUT = Path(__file__).resolve().parents[3], Path(__file__).parent


def pairs():
    x = load_tables(ROOT / "results/backlog/E17/natural")["natural"]
    x["kind_a"], x["kind_b"] = (x[f"proxy_{s}"].str.split("|").str[0] for s in "ab")
    x["group"] = np.where(x.kind_a == x.kind_b, "same kind, other seed", "different kinds")
    x["dr2"], x["df1"] = (x.r2_a - x.r2_b).abs(), (x.f1_a - x.f1_b).abs()
    x["rel_leak"] = x.leak_gap_pairwise / ((x.leak_a + x.leak_b) / 2)
    return x


def tolerances(x):
    return {"strict (0.01 / 0.005)": (x.dr2 <= .01) & (x.leak_gap_pairwise <= .005),
            "loose (0.03 / 0.02)": (x.dr2 <= .03) & (x.leak_gap_pairwise <= .02),
            "relative (0.01 / 10 %)": (x.dr2 <= .01) & (x.rel_leak <= .10),
            "all pairs": pd.Series(True, x.index)}


def summary(h):
    w = h.groupby(["c", "seed"])[["jaccard", "df1"]].mean()
    f = boot(w.df1)
    return dict(encoder_pairs=len(h), **{k if k == "worlds" else f"jaccard_{k}": v for k, v in boot(w.jaccard).items()},
                f1_gap=f["mean"], f1_gap_lo=f["lo"], f1_gap_hi=f["hi"], identical_graphs=float((h.jaccard == 0).mean()))


if __name__ == "__main__":
    x = pairs()
    rows, comp = [], []
    for tol, m in tolerances(x).items():
        y = x[m]
        for c, hc in [(c, y[y.c == c]) for c in sorted(x.c.unique())] + [("all", y)]:
            for g, h in [("any", hc)] + list(hc.groupby("group")):
                if len(h):
                    rows.append(dict(tolerance=tol, c=c, group=g, **summary(h)))
        k = y.groupby(["c", "kind_a", "kind_b"]).agg(encoder_pairs=("jaccard", "size"), worlds=("seed", "nunique"),
                                                      jaccard=("jaccard", "mean"), f1_gap=("df1", "mean")).reset_index()
        comp.append(k.assign(tolerance=tol))
    pd.DataFrame(rows).to_csv(OUT / "matched.csv", index=False, float_format="%.5g")
    pd.concat(comp).to_csv(OUT / "composition.csv", index=False, float_format="%.5g")

    e = pd.concat([x[["c", "seed", f"kind_{s}", f"seed_{s}", f"r2_{s}", f"leak_{s}", f"f1_{s}"]].set_axis(
        ["c", "seed", "kind", "model_seed", "r2", "leak", "f1"], axis=1) for s in "ab"]).drop_duplicates()
    e.groupby(["c", "kind"])[["r2", "leak", "f1"]].mean().reset_index().to_csv(
        OUT / "leak_scale.csv", index=False, float_format="%.5g")

    y = x[x.dr2 <= .01].copy()
    y["leak_gap_bin"] = pd.cut(y.rel_leak, [0, .02, .05, .1, .2, .5, np.inf])
    cl = [dict(c=c, relative_leak_gap=str(b), **summary(h)) for (c, b), h in y.groupby(["c", "leak_gap_bin"], observed=True)]
    pd.DataFrame(cl).to_csv(OUT / "closeness.csv", index=False, float_format="%.5g")

    ys = []
    for name, path in (("22dec", "results/signed/signed"), ("E01", "results/backlog/E01/signed")):
        if (ROOT / path / "parts").exists():
            g = load_tables(ROOT / path)["graphs"]
            g = g[(g.n == 5000) & (g.arm == "reflected") & g.proxy.str.endswith("|full")]
            ys += [dict(study=name, c=c, proxy=p, **boot(h.jaccard)) for (c, p), h in g.groupby(["c", "proxy"])]
    pd.DataFrame(ys).to_csv(OUT / "yardstick.csv", index=False, float_format="%.5g")

    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.max_rows", 200):
        for f in ("matched", "composition", "leak_scale", "closeness", "yardstick"):
            print(f"\n## {f}\n", pd.read_csv(OUT / f"{f}.csv").round(3).to_string(index=False))
