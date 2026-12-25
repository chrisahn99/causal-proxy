"""E20 next to the 22 Dec study: same worlds, same cells (VAE and iVAE, N = 5,000), three trainings (seeds 0, 1, 2).

    PYTHONPATH=src python docs/backlog/E20/compare.py

Needs results/signed/signed (22 Dec, training seed 0), results/backlog/E20/signed (seed 1), results/backlog/E20/m2/signed
(seed 2) and results/backlog/E20/check_m0/signed (seed 0 again, data seed 2100). Applies READING_RULE.md and writes
check_m0, verdict_by_training, f1_by_training, training_gaps, spread, graph_distance and levels (.csv).
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from cei_ivae.proxy.signed_analysis import boot, signed_tables, verdict
from cei_ivae.proxy.signed_study import load_tables

ROOT, OUT = Path(__file__).resolve().parents[3], Path(__file__).parent
RES = ROOT / "results/backlog/E20"
PATHS = {0: ROOT / "results/signed/signed", 1: RES / "signed", 2: RES / "m2/signed"}
PROXIES = ["vae|full", "ivae|full", "vae|lpo", "ivae|lpo"]
KEY = ["c", "seed", "proxy"]


def load(m):
    """Tables of one training seed, cut to the cells that all three share. 'none' and 'oracle' rows are kept."""
    t = load_tables(PATHS[m])
    return {k: v[(v.n == 5000) & ~v.proxy.str.startswith("pca")].reset_index(drop=True) for k, v in t.items()}


def check_m0(old):
    """R0: largest absolute difference with the 22 Dec tables, column by column, on data seed 2100."""
    rows = []
    for k, a in load_tables(RES / "check_m0/signed").items():
        b = old[k][old[k].seed == 2100]
        by = [c for c in ("c", "proxy", "arm", "other", "level", "i", "j") if c in a]
        a, b = (x.sort_values(by).reset_index(drop=True) for x in (a, b))
        assert len(a) == len(b), k
        missing = sorted(set(a.columns) ^ set(b.columns))       # 'graph' (always "er" here) was added after 22 Dec
        a, b = a.drop(columns=missing, errors="ignore"), b.drop(columns=missing, errors="ignore")
        num = [c for c in a.select_dtypes(["number", "bool"]) if c != "seconds"]
        d = (a[num].astype(float) - b[num].astype(float)).abs().max()
        txt = [c for c in a.columns.difference(num + ["seconds"])]
        rows.append(dict(table=k, rows=len(a), largest_difference=d.max(), column=d.idxmax(),
                         text_equal=bool((a[txt].fillna("") == b[txt].fillna("")).all().all()),
                         columns_in_one_only=" ".join(missing)))
    return pd.DataFrame(rows)


def changes(tabs):
    """One row per training, world and encoder: F1 as trained, mirrored, zero coupling, and the change."""
    out = []
    for m, t in tabs.items():
        p = t["graphs"][t["graphs"].proxy.isin(PROXIES)].pivot(index=KEY, columns="arm", values="skel_f1")
        r2 = t["graphs"][t["graphs"].arm == "native"].set_index(KEY).r2
        out.append(p.assign(change=p.reflected - p.native, r2=r2, training=m).reset_index())
    return pd.concat(out, ignore_index=True)


def by_training(x):
    rows = []
    avg = x.groupby(KEY).change.mean().reset_index().assign(training="mean of 3")
    for m, g in list(x.groupby("training")) + [("mean of 3", avg)]:
        for p in PROXIES:
            for c in ("all", 4, 10, 18):
                v = g[(g.proxy == p) & ((g.c == c) if c != "all" else True)].change
                rows.append(dict(training=m, proxy=p, c=c, **boot(v), positive=int((v > 0).sum())))
    return pd.DataFrame(rows)


def gaps(x):
    """R2: paired difference of the F1 change between two trainings; range of the three means; worlds positive in all."""
    rows = []
    for p in PROXIES:
        w = x[x.proxy == p].pivot(index=["c", "seed"], columns="training", values="change")
        r = dict(proxy=p, range_of_means=w.mean().max() - w.mean().min(), positive_in_all=int((w > 0).all(axis=1).sum()),
                 worlds=len(w))
        for a, b in ((1, 0), (2, 0), (2, 1)):
            q = boot(w[a] - w[b])
            r.update({f"{a}-{b}": q["mean"], f"{a}-{b}_lo": q["lo"], f"{a}-{b}_hi": q["hi"]})
        rows.append(r)
    return pd.DataFrame(rows)


def spread(x):
    """R3: one-way random-effects split of the F1 change (and of the native F1) at fixed c. ``sd_training``: between
    trainings of one world. ``sd_world``: between worlds, training noise removed. 'all' averages the variances over c."""
    rows = []
    for what in ("change", "native"):
        for p in PROXIES:
            acc = []
            for c in (4, 10, 18):
                w = x[(x.proxy == p) & (x.c == c)].pivot(index="seed", columns="training", values=what)
                within = w.var(axis=1, ddof=1).mean()
                acc.append((within, max(w.mean(axis=1).var(ddof=1) - within / w.shape[1], 0.0)))
                rows.append(dict(quantity=what, proxy=p, c=c, sd_training=acc[-1][0] ** .5, sd_world=acc[-1][1] ** .5))
            a, b = np.mean(acc, axis=0)
            rows.append(dict(quantity=what, proxy=p, c="all", sd_training=a ** .5, sd_world=b ** .5))
    d = pd.DataFrame(rows)
    return d.assign(training_share=d.sd_training ** 2 / (d.sd_training ** 2 + d.sd_world ** 2))


def _jac(a, b):
    u = (a | b).sum()
    return 1 - (a & b).sum() / u if u else 0.0


def distances(tabs):
    """Two trainings of one encoder against an encoder and its mirror image: links that differ (Jaccard distance), tests
    of the fixed list that differ, and correlation of the signed term. World = average over trainings (or their pairs)."""
    B = {m: t["bank"].sort_values(["c", "seed", "proxy", "i", "j"]) for m, t in tabs.items()}
    G = {m: {k: g for k, g in b.groupby(KEY)} for m, b in B.items()}
    for m, t in tabs.items():                       # the edges in the bank must give the distance stored by the study
        j = t["graphs"][t["graphs"].arm == "reflected"].set_index(KEY).jaccard
        for k, g in G[m].items():
            assert abs(_jac(g.edge_native.to_numpy(bool), g.edge_reflected.to_numpy(bool)) - j[k]) < 1e-9
    rows = []
    for k in G[0]:
        r = dict(zip(KEY, k))
        for a, b in itertools.combinations(tabs, 2):
            x, y = G[a][k], G[b][k]
            assert (x[["i", "j"]].to_numpy() == y[["i", "j"]].to_numpy()).all()
            rows.append(dict(**r, pair="two trainings", links=_jac(x.edge_native.to_numpy(bool), y.edge_native.to_numpy(bool)),
                             tests=(x.dep_native.to_numpy() != y.dep_native.to_numpy()).mean(),
                             signed_corr=np.corrcoef(x.signed, y.signed)[0, 1]))
        for m in tabs:
            x = G[m][k]
            rows.append(dict(**r, pair="proxy and mirror", links=_jac(x.edge_native.to_numpy(bool), x.edge_reflected.to_numpy(bool)),
                             tests=(x.dep_native != x.dep_reflected).mean(), signed_corr=np.nan))
    w = pd.DataFrame(rows).groupby(KEY + ["pair"]).mean().reset_index()
    out = []
    for (p, pair), g in w.groupby(["proxy", "pair"]):
        for c in ("all", 4, 10, 18):
            h = g if c == "all" else g[g.c == c]
            q = {f"{v}{s}": boot(h[v])[k] for v in ("links", "tests") for s, k in (("", "mean"), ("_lo", "lo"), ("_hi", "hi"))}
            out.append(dict(proxy=p, pair=pair, c=c, **q, signed_corr=h.signed_corr.mean(), signed_corr_min=h.signed_corr.min(),
                            worlds=len(h)))
    return pd.DataFrame(out)


if __name__ == "__main__":
    tabs = {m: load(m) for m in PATHS}
    worlds = [set(map(tuple, t["graphs"][["c", "seed"]].drop_duplicates().to_numpy())) for t in tabs.values()]
    assert worlds[0] == worlds[1] == worlds[2] and len(worlds[0]) == 36
    # the data are the same for the three trainings: rows that involve no network must be identical
    ref = [t["graphs"][t["graphs"].proxy.isin(["none", "oracle"])].sort_values(KEY)[["skel_f1", "bank_error"]].to_numpy() for t in tabs.values()]
    assert np.array_equal(ref[0], ref[1]) and np.array_equal(ref[0], ref[2])
    v = pd.concat([verdict(signed_tables(t)).assign(training=m) for m, t in tabs.items()])
    x = changes(tabs)
    res = dict(check_m0=check_m0(tabs[0]), verdict_by_training=v, f1_by_training=by_training(x), training_gaps=gaps(x),
               spread=spread(x), graph_distance=distances(tabs),
               levels=x.groupby(["proxy", "c", "training"])[["native", "reflected", "zero", "r2"]].mean().reset_index())
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.max_rows", 200):
        for name, d in res.items():
            d.to_csv(OUT / f"{name}.csv", index=False, float_format="%.5g")
            print(f"\n## {name}\n{d.round(3).to_string(index=False)}")
