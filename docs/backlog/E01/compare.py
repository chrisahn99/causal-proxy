"""E01 next to the 22 Dec study restricted to the same cell (c = 10, same N, same proxies, same code).

    PYTHONPATH=src python docs/backlog/E01/compare.py

The 22 Dec verdict pools c = 4, 10 and 18; E01 has c = 10 only, so the two verdict tables are not directly comparable.
Needs results/signed/signed (22 Dec) and results/backlog/E01/signed. Writes verdict_vs_22dec.csv, by_n.csv, worlds.csv and
bank_error.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from cei_ivae.proxy.signed_analysis import WORLD, boot, signed_tables, verdict
from cei_ivae.proxy.signed_study import load_tables

ROOT, OUT = Path(__file__).resolve().parents[3], Path(__file__).parent


def diff(a, b, n_boot=5000, seed=0):
    """Difference of two means over independent groups of worlds."""
    r = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = a[r.integers(0, len(a), (n_boot, len(a)))].mean(1) - b[r.integers(0, len(b), (n_boot, len(b)))].mean(1)
    return a.mean() - b.mean(), *np.quantile(m, [.025, .975])


def f1_worlds(t):
    p = t["graphs"].groupby(WORLD + ["proxy", "arm"]).skel_f1.mean().unstack("arm").dropna(subset=["reflected"])
    return (p.reflected - p.native).rename("f1_change").reset_index()


def flip_worlds(t):
    b = t["bank"]
    return (b.dep_native != b.dep_reflected).groupby([b[k] for k in WORLD + ["proxy"]]).mean().rename("flips").reset_index()


def bank_errors(t):
    """Wrong decisions on the frozen bank, native against reflected, per world (N averaged first)."""
    p = t["graphs"].groupby(WORLD + ["proxy", "arm"]).bank_error.mean().unstack("arm").dropna(subset=["reflected"])
    return p.reset_index()


if __name__ == "__main__":
    new = load_tables(ROOT / "results/backlog/E01/signed")
    old = {k: v[v.c == 10] for k, v in load_tables(ROOT / "results/signed/signed").items()}
    assert not set(new["graphs"].seed) & set(old["graphs"].seed)
    vn, vo = verdict(signed_tables(new)), verdict(signed_tables(old))
    v = vn.merge(vo, on=["rule", "item", "bar"], suffixes=("_E01", "_22dec_c10"))
    assert len(v) == len(vn) == len(vo)
    v.to_csv(OUT / "verdict_vs_22dec.csv", index=False, float_format="%.5g")

    rows = []
    for f, name in ((f1_worlds, "f1_change"), (flip_worlds, "flips")):
        a, b = f(new), f(old)
        for p in sorted(a.proxy.unique()):
            x, y = a[a.proxy == p][name], b[b.proxy == p][name]
            d, lo, hi = diff(x, y)
            rows.append(dict(quantity=name, proxy=p, E01=x.mean(), positive_E01=int((x > 0).sum()), worlds_E01=len(x),
                             dec22=y.mean(), positive_22dec=int((y > 0).sum()), worlds_22dec=len(y), diff=d, lo=lo, hi=hi))
    pd.DataFrame(rows).to_csv(OUT / "worlds.csv", index=False, float_format="%.5g")

    rows = []
    for n, g in new["graphs"].groupby("n"):
        p = g.pivot_table(index=["seed", "proxy"], columns="arm", values="skel_f1")
        for prox, h in p.dropna(subset=["reflected"]).groupby("proxy"):
            d = h.reflected - h.native
            rows.append(dict(n=n, proxy=prox, **boot(d), improved=int((d > 0).sum())))
    pd.DataFrame(rows).to_csv(OUT / "by_n.csv", index=False, float_format="%.5g")
    rows = []
    for data, t in (("E01", new), ("22dec_c10", old)):
        for p, h in bank_errors(t).groupby("proxy"):
            rows.append(dict(data=data, proxy=p, native=h.native.mean(), reflected=h.reflected.mean(),
                             **boot(h.reflected - h.native)))
    pd.DataFrame(rows).to_csv(OUT / "bank_error.csv", index=False, float_format="%.5g")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        for f in ("verdict_vs_22dec", "worlds", "by_n", "bank_error"):
            print(f"\n## {f}\n", pd.read_csv(OUT / f"{f}.csv").round(3).to_string(index=False))
