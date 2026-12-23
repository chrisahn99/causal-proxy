"""E06, rules B1 to B4: signed bias (the official table has |target| only) and calibration, unit = world.

    PYTHONPATH=src python docs/backlog/E06/signed_bias.py            # reads results/backlog/E06, and results/signed if there
"""
from pathlib import Path

import numpy as np
import pandas as pd

from cei_ivae.proxy.linear_world import linear_world, pure_child_world
from cei_ivae.proxy.signed_analysis import boot
from cei_ivae.proxy.signed_study import load_tables

ROOT, OUT = Path(__file__).resolve().parents[3], Path(__file__).parent


def signs(kind, c, seed, i, j):
    """Sign of what the confounders alone would add to Cov(X_i, X_j). Loadings have random signs."""
    W = pure_child_world(c, seed) if kind == "pure_child" else linear_world(30, 3, c, 2.0, seed=seed)
    L = W.M[W.d:, :W.d]                                     # total effect of each H on each X
    return np.sign((L[:, i] * L[:, j]).sum(0))


def per_world(z):
    z = z[z.cls != "T"].copy()
    z["sign"] = np.nan
    for (cell, c, s), g in z.groupby(["cell", "c", "seed"]):
        z.loc[g.index, "sign"] = signs(cell, c, s, g.i.to_numpy(), g.j.to_numpy())
    # a class-O pair can have no confounder path: sign 0, left out of the signed mean, kept elsewhere
    z["signed"] = np.where(z.sign == 0, np.nan, z.target * z.sign)
    z["abs_target"] = z.target.abs()
    k = ["cell", "c", "n", "proxy", "arm"]
    return z.groupby(k + ["seed"])[["signed", "abs_target", "z_sd", "reject"]].mean().reset_index(), k


def summary(z):
    w, k = per_world(z)
    rows = []
    for key, g in w.groupby(k):
        r = dict(zip(k, key), worlds=len(g))
        for m in ("signed", "abs_target", "z_sd", "reject"):
            b = boot(g[m])
            r.update({m: b["mean"], f"{m}_lo": b["lo"], f"{m}_hi": b["hi"]})
        c, full, plain = r["c"], r["proxy"].endswith("full"), r["arm"] == "mean"
        r["theory"] = (-1 / (c - 1) if full else 1 / c) if r["cell"] == "pure_child" and plain else np.nan
        if r["cell"] == "pure_child" and plain:
            r["B1"], r["B2"] = abs(r["signed"] - r["theory"]) <= .005, .95 <= r["z_sd"] <= 1.05
        if (full and r["arm"] == "variance") or (not full and r["arm"] == "calibrated"):
            r["B3" if r["cell"] == "pure_child" else "B4"] = r["abs_target"] < .005 and .005 <= r["reject"] <= .02
        rows.append(r)
    return pd.DataFrame(rows), w


if __name__ == "__main__":
    t, w = summary(load_tables(ROOT / "results/backlog/E06/null")["null"])
    t.to_csv(OUT / "signed_bias.csv", index=False, float_format="%.5g")
    w.to_csv(OUT / "worlds.csv", index=False, float_format="%.5g")
    if (ROOT / "results/signed/null/parts").exists():
        o, _ = summary(load_tables(ROOT / "results/signed/null")["null"].query("proxy.str.startswith('vae') == False"))
        o.to_csv(OUT / "signed_bias_22dec_c10.csv", index=False, float_format="%.5g")
    with pd.option_context("display.width", 200, "display.max_rows", 200, "display.max_columns", 40):
        print(t.drop(columns=[c for c in t if c.endswith(("_lo", "_hi"))]).round(4).to_string(index=False))
