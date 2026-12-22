"""Analysis of the signed-coupling study: applies the decision rule of docs/SIGNED_COUPLING.md, Section 1.

The unit is the world: nested sample sizes are averaged within a world first, intervals resample worlds."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .queries import auc

WORLD = ["cell", "mechanism", "c", "seed"]
BAR_D0, BAR_D1, BAR_D2A, RECALL_LOSS = 1e-8, 0.05, 1.5, 0.02


def boot(per_world: pd.Series | np.ndarray, n_boot: int = 5000, seed: int = 0) -> Dict[str, float]:
    v = np.asarray(per_world, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return dict(mean=np.nan, lo=np.nan, hi=np.nan, worlds=0)
    m = v[np.random.default_rng(seed).integers(0, len(v), (n_boot, len(v)))].mean(1)
    return dict(mean=float(v.mean()), lo=float(np.quantile(m, .025)), hi=float(np.quantile(m, .975)), worlds=len(v))


def boot_ratio(num: np.ndarray, den: np.ndarray, n_boot: int = 5000, seed: int = 0) -> Dict[str, float]:
    """Ratio of the world means of ``num`` and ``den``, resampling worlds."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    ok = np.isfinite(num) & np.isfinite(den)
    num, den = num[ok], den[ok]
    ix = np.random.default_rng(seed).integers(0, len(num), (n_boot, len(num)))
    r = num[ix].mean(1) / den[ix].mean(1)
    return dict(mean=float(num.mean() / den.mean()), lo=float(np.quantile(r, .025)), hi=float(np.quantile(r, .975)),
                worlds=len(num))


def _by(df: pd.DataFrame, keys, fn) -> pd.DataFrame:
    rows = []
    for k, g in df.groupby(keys, sort=True):
        rows.append({**dict(zip(keys, k if isinstance(k, tuple) else (k,))), **fn(g)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# study 1
# ----------------------------------------------------------------------------
def signed_tables(t: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    g, b, dv, rp = t["graphs"], t["bank"].copy(), t["divergence"], t["replay"]
    out = {}
    err = [c for c in g if c.startswith("err_")]
    out["moments"] = g[g.arm.isin(["reflected", "zero"])].groupby(["proxy", "arm"])[err].max().reset_index()

    m = ["skel_f1", "skel_n_edges", "T_recall", "C_linked_share", "O_linked_share", "bank_error", "jaccard", "r2"]
    out["graphs"] = g.groupby(["c", "n", "proxy", "arm"])[m].mean().reset_index()
    w = g.groupby(WORLD + ["proxy", "arm"])[m].mean().reset_index()
    p = w.pivot_table(index=WORLD + ["proxy"], columns="arm", values="skel_f1")
    rows = []
    for (c, prox), h in list(p.groupby(["c", "proxy"])) + [(("all", x), y) for x, y in p.groupby("proxy")]:
        for arm in ("reflected", "zero"):
            if arm in h and h[arm].notna().any():
                dd = h[arm] - h["native"]
                rows.append(dict(c=c, proxy=prox, arm=arm, **boot(dd), improved=int((dd > 0).sum())))
    out["f1_change"] = pd.DataFrame(rows)

    # D1: fixed queries
    b["flip"] = b.dep_native != b.dep_reflected
    b["flip_zero"] = b.dep_native != b.dep_zero
    fw = b.groupby(WORLD + ["proxy"])[["flip", "flip_zero"]].mean().reset_index()
    rows = []
    for (c, prox), h in list(fw.groupby(["c", "proxy"])) + [(("all", x), y) for x, y in fw.groupby("proxy")]:
        rows.append(dict(c=c, proxy=prox, **boot(h.flip), zero=float(h.flip_zero.mean())))
    out["bank_flips"] = pd.DataFrame(rows)
    r = rp[rp.other == "reflected"].groupby(["proxy", "level"])[["size", "sum"]].sum().reset_index()
    out["replay_flips"] = r.assign(flip_rate=r["sum"] / r["size"])

    # D2a: initial divergence -> final edge difference, in the predicted direction
    x = dv[dv.other == "reflected"].copy()
    x["init"] = (x.level == 0) & (x.kind == "test")
    x["diff"] = x.edge_a != x.edge_b
    s0 = x.init
    # at S = {} the arm that accepts removes the edge, so an edge can survive only in the arm that rejected
    x["pred_ok"] = s0 & x["diff"]

    def d2a(h):
        i = h.init
        return dict(p_init=float(i.mean()), p_diff_init=float(h.loc[i, "diff"].mean()) if i.any() else np.nan,
                    p_diff_all=float(h["diff"].mean()),
                    explained=float(i[h["diff"]].mean()) if h["diff"].any() else np.nan,
                    first_is_test=float((h.kind[h["diff"]] == "test").mean()) if h["diff"].any() else np.nan)
    dw = _by(x, WORLD + ["proxy"], d2a)
    rows = []
    for prox, h in dw.groupby("proxy"):
        rows.append(dict(proxy=prox, **boot_ratio(h.p_diff_init, h.p_diff_all),
                         **h[["p_init", "p_diff_init", "p_diff_all", "explained", "first_is_test"]].mean().to_dict()))
    out["initial_divergence"] = pd.DataFrame(rows)

    # D2b: which score predicts the native false links
    nb = b[b.cls != "T"]

    def d2b(h):
        y = h.edge_native.astype(bool)
        return dict(signed=auc(h.rho_native.abs(), y), unsigned=auc(h.rho_unsigned.abs(), y), leak=auc(h.leak, y),
                    residual=auc(h.residual.abs(), y))
    aw = _by(nb, WORLD + ["n", "proxy"], d2b).groupby(WORLD + ["proxy"]).mean(numeric_only=True).reset_index()
    rows = []
    for prox, h in aw.groupby("proxy"):
        base = h[["signed", "unsigned", "leak", "residual"]].mean().to_dict()
        for other in ("unsigned", "leak"):
            rows.append(dict(proxy=prox, against=other, **boot(h.signed - h[other]), **base))
    out["error_prediction"] = pd.DataFrame(rows)
    return out


# ----------------------------------------------------------------------------
# studies 2 to 4
# ----------------------------------------------------------------------------
def corrections_tables(t: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    g = t["graphs"].copy()
    g["false_links"] = g.C_linked + g.O_linked
    m = ["skel_f1", "T_recall", "false_links", "C_linked", "O_linked", "departure", "bank_absrho_C", "bank_dep_C"]
    out = {"corrections": g.groupby(["cell", "c", "proxy", "arm"])[m].mean().reset_index()}
    s = g[g.cell == "sparse"].set_index(["seed", "proxy", "arm"])
    lrps = s.xs(("lrps_ges", "baseline"), level=["proxy", "arm"]).skel_f1
    naive = s.xs(("none", "mean"), level=["proxy", "arm"]).skel_f1
    rows = []
    for (prox, arm), h in g[g.cell == "sparse"].groupby(["proxy", "arm"]):
        if prox in ("none", "oracle") or arm in ("mean", "baseline"):
            continue
        a, b = s.xs((prox, arm), level=["proxy", "arm"]), s.xs((prox, "mean"), level=["proxy", "arm"])
        r = dict(proxy=prox, arm=arm)
        for nm, d in (("false_links", a.false_links - b.false_links), ("O_links", a.O_linked - b.O_linked),
                      ("T_recall", a.T_recall - b.T_recall), ("f1", a.skel_f1 - b.skel_f1),
                      ("f1_vs_lrps", a.skel_f1 - lrps), ("f1_vs_naive", a.skel_f1 - naive)):
            q = boot(d)
            r.update({nm: q["mean"], f"{nm}_lo": q["lo"], f"{nm}_hi": q["hi"]})
        r["promote"] = bool(not prox.startswith("exact") and r["false_links_hi"] < 0
                            and r["T_recall"] >= -RECALL_LOSS and r["f1_vs_lrps_hi"] >= 0)
        rows.append(r)
    out["remedies"] = pd.DataFrame(rows)
    return out


def second_view_tables(t: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    g = t["graphs"]
    m = ["skel_f1", "bank_error", "T_recall", "C_linked_share", "O_linked_share"]
    out = {"views": g.groupby(["mechanism", "test", "proxy", "arm", "view"])[m].mean().reset_index()}
    k = ["mechanism", "test", "seed"]
    f = g.pivot_table(index=k, columns=["proxy", "arm", "view"], values="skel_f1")
    e = g.pivot_table(index=k, columns=["proxy", "arm", "view"], values="bank_error")
    rows = []
    for prox in [x for x in g.proxy.unique() if x not in ("none", "oracle")]:
        for (mech, test), idx in f.groupby(level=["mechanism", "test"]).groups.items():
            F, E = f.loc[idx], e.loc[idx]
            nat = F[(prox, "native")]
            q = dict(gain=(nat[2] - nat[1]) - (F[("none", "native")][2] - F[("none", "native")][1]),
                     bank_error_change=(E[(prox, "native")][2] - E[(prox, "native")][1])
                     - (E[("none", "native")][2] - E[("none", "native")][1]))
            arm = "reflected_nl" if mech != "linear" else "reflected"
            q["reflect_view1"] = F[(prox, arm)][1] - nat[1]
            q["reflect_view2"] = F[(prox, arm)][2] - nat[2]
            for nm, d in q.items():
                rows.append(dict(mechanism=mech, test=test, proxy=prox, quantity=nm, **boot(d)))
    out["view_effects"] = pd.DataFrame(rows)
    return out


def null_tables(t: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    z = t["null"]
    z = z[z.cls != "T"].assign(abs_target=lambda d: d.target.abs())
    keys = ["cell", "c", "n", "proxy", "arm"]
    return {"null": z.groupby(keys)[["abs_target", "z_sd", "reject"]].mean().reset_index()}


def swap_tables(t: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Share of sampled pairs whose edge changes: everything reflected, only the pair's own tests, everything else."""
    x = t["swap"].copy()
    for arm in ("reflected", "own", "rest"):
        x[arm] = (x[f"edge_{arm}"] != x.edge_native).astype(float)
    rows = []
    for (p, cls), h in list(x.groupby(["proxy", "cls"])) + [((p, "all"), h) for p, h in x.groupby("proxy")]:
        for arm in ("reflected", "own", "rest"):
            rows.append(dict(proxy=p, cls=cls, changed=arm, **boot(h.groupby(WORLD)[arm].mean())))
    # among the pairs that change when everything is reflected: does the pair's own reflection, or the others', suffice?
    y, rep = x[x.reflected == 1], []
    for p, h in y.groupby("proxy"):
        w = h.groupby(WORLD)[["own", "rest"]].mean()
        rep.append(dict(proxy=p, changed_pairs=len(h), own=w.own.mean(), rest=w["rest"].mean(), **boot(w.own - w["rest"])))
    return {"swap": pd.DataFrame(rows), "swap_reproduced": pd.DataFrame(rep)}


def natural_tables(t: Dict[str, pd.DataFrame], tol_r2=(0.01, 0.03), tol_leak=(0.005, 0.02)) -> Dict[str, pd.DataFrame]:
    """Graph distance of unmodified encoder pairs whose recovery and leakage both agree within a tolerance."""
    x, rows = t["natural"].copy(), []
    x["input"] = x.proxy_a.str.split("|").str[1]
    for inp, g in x.groupby("input"):
        for a, b in zip(tol_r2, tol_leak):
            m = g[((g.r2_a - g.r2_b).abs() <= a) & (g.leak_gap_pairwise <= b)]
            w = m.groupby(WORLD).agg(jaccard=("jaccard", "mean"))
            gap = (m.f1_a - m.f1_b).abs().groupby([m[k] for k in WORLD]).mean()
            rows.append(dict(input=inp, tol_r2=a, tol_leak=b, encoder_pairs=len(m), abs_f1_gap=float(gap.mean()),
                             **{f"jaccard_{k}" if k != "worlds" else k: v for k, v in boot(w.jaccard).items()}))
    return {"natural": pd.DataFrame(rows)}


# ----------------------------------------------------------------------------
# verdict
# ----------------------------------------------------------------------------
def verdict(s: Dict[str, pd.DataFrame], c: Dict[str, pd.DataFrame] | None = None,
            v: Dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    rows = []
    e = s["moments"].filter(like="err_").to_numpy().max()
    rows.append(dict(rule="D0", item="moment identities", value=e, lo=np.nan, hi=np.nan, bar=BAR_D0, ok=e < BAR_D0))
    f = s["bank_flips"]
    for r in f[f.c == "all"].itertuples():
        rows.append(dict(rule="D1", item=r.proxy, value=r.mean, lo=r.lo, hi=r.hi, bar=BAR_D1, ok=r.lo > BAR_D1))
    for r in s["initial_divergence"].itertuples():
        rows.append(dict(rule="D2a", item=r.proxy, value=r.mean, lo=r.lo, hi=r.hi, bar=BAR_D2A, ok=r.lo > BAR_D2A))
    for r in s["error_prediction"].itertuples():
        rows.append(dict(rule="D2b", item=f"{r.proxy} vs {r.against}", value=r.mean, lo=r.lo, hi=r.hi, bar=0.0,
                         ok=r.lo > 0))
    if c is not None:
        for r in c["remedies"].itertuples():
            rows.append(dict(rule="remedy", item=f"{r.proxy} {r.arm}", value=r.f1, lo=r.f1_lo, hi=r.f1_hi, bar=np.nan,
                             ok=r.promote))
    if v is not None:
        w = v["view_effects"]
        for r in w[w.quantity == "gain"].itertuples():
            rows.append(dict(rule="validity", item=f"{r.mechanism} {r.test} {r.proxy}", value=r.mean, lo=r.lo, hi=r.hi,
                             bar=0.0, ok=r.lo > 0))
    return pd.DataFrame(rows)
