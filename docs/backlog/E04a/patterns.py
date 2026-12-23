"""E04a / E04b, rules P1 to P4 of READING_RULE.md, cell by cell. Unit = world; all differences are paired.

    PYTHONPATH=src python docs/backlog/E04a/patterns.py E04a      # then E04b
"""
import sys
from pathlib import Path

import pandas as pd

from cei_ivae.proxy.signed_analysis import RECALL_LOSS, boot
from cei_ivae.proxy.signed_study import load_tables

ROOT = Path(__file__).resolve().parents[3]
CELL = ["c", "n"]
QUANT = ["false_links", "C_linked", "O_linked", "bank_absrho_C", "T_recall", "skel_f1"]
# rule: (encoder input, correction, quantity, predicted sign)
RULES = {"P1": ("full", "variance", "false_links", -1), "P2": ("lpo", "variance", "bank_absrho_C", 1),
         "P2_links": ("lpo", "variance", "false_links", 1), "P3": ("lpo", "calibrated", "O_linked", 1)}


def load(root):
    g = load_tables(Path(root) / "corrections")["graphs"]
    return g.assign(false_links=g.C_linked + g.O_linked)


def differences(g):
    """Correction minus plain mean, same world and proxy: mean, 95 % interval, worlds going up / down."""
    s = g[g.arm != "baseline"].set_index(CELL + ["seed", "proxy", "arm"])[QUANT]
    base = s.xs("mean", level="arm")
    rows = []
    for (c, n, p, a), h in s.groupby(level=["c", "n", "proxy", "arm"]):
        if a == "mean":
            continue
        d = h.droplevel("arm") - base.loc[h.droplevel("arm").index]
        for q in QUANT:
            rows.append(dict(c=c, n=n, proxy=p, arm=a, quantity=q, **boot(d[q]), up=int((d[q] > 0).sum()),
                             down=int((d[q] < 0).sum())))
    return pd.DataFrame(rows)


def rules(d, frac=5 / 6):
    rows = []
    for name, (inp, arm, q, sign) in RULES.items():
        x = d[d.proxy.str.endswith("|" + inp) & (d.arm == arm) & (d.quantity == q)]
        for r in x.itertuples():
            side, ok_ci = (r.up, r.lo > 0) if sign > 0 else (r.down, r.hi < 0)
            rows.append(dict(rule=name, c=r.c, n=r.n, proxy=r.proxy, mean=r.mean, lo=r.lo, hi=r.hi, worlds=r.worlds,
                             predicted_way=side, holds=bool(ok_ci and side >= frac * r.worlds)))
    return pd.DataFrame(rows)


def enough(g):
    """P4: every proxy x correction against the true H, LRpS + GES and no proxy; promotion rule per cell."""
    s, rows = g.set_index(CELL + ["seed", "proxy", "arm"]).sort_index(), []
    for (c, n), h in g.groupby(CELL):
        x = s.loc[(c, n)]
        ref = {k: x.xs(v, level=["proxy", "arm"]) for k, v in (("true_H", ("oracle", "mean")), ("lrps", ("lrps_ges", "baseline")),
                                                               ("naive", ("none", "mean")))}
        for p, a in h.loc[h.proxy.str.contains("|", regex=False), ["proxy", "arm"]].drop_duplicates().itertuples(index=False):
            y, m = x.xs((p, a), level=["proxy", "arm"]), x.xs((p, "mean"), level=["proxy", "arm"])
            r = dict(c=c, n=n, proxy=p, arm=a, false_links=y.false_links.mean(), f1=y.skel_f1.mean())
            for nm, v in (("extra_false_vs_true_H", y.false_links - ref["true_H"].false_links),
                          ("f1_vs_lrps", y.skel_f1 - ref["lrps"].skel_f1), ("f1_vs_naive", y.skel_f1 - ref["naive"].skel_f1)):
                b = boot(v)
                r.update({nm: b["mean"], f"{nm}_lo": b["lo"], f"{nm}_hi": b["hi"]})
            fl, tr = boot(y.false_links - m.false_links), (y.T_recall - m.T_recall).mean()
            r["matches_true_H"] = r["extra_false_vs_true_H_hi"] <= 1
            r["promote"] = bool(a != "mean" and not p.startswith("exact") and fl["hi"] < 0 and tr >= -RECALL_LOSS
                                and r["f1_vs_lrps_hi"] >= 0)
            rows.append(r)
    return pd.DataFrame(rows)


def write(g, out):
    d = differences(g)
    r, e = rules(d), enough(g)
    for name, t in (("differences", d), ("rules", r), ("enough", e)):
        t.to_csv(out / f"{name}.csv", index=False, float_format="%.5g")
    return d, r, e


if __name__ == "__main__":
    task = sys.argv[1]
    g = load(ROOT / f"results/backlog/{task}")
    d, r, e = write(g, ROOT / f"docs/backlog/{task}")
    with pd.option_context("display.width", 200, "display.max_rows", 400, "display.max_columns", 40):
        print(r.round(3).to_string(index=False))
        print("\ncells where the rule holds, out of", r[CELL].drop_duplicates().shape[0])
        print(r.pivot_table(index="rule", columns="proxy", values="holds", aggfunc="sum").to_string())
        x = e[(e.arm == "variance") & (e.proxy == "exact|full")]
        print(x[["c", "n", "false_links", "extra_false_vs_true_H", "extra_false_vs_true_H_hi", "matches_true_H"]].round(3).to_string(index=False))
        print("promoted:", e[e.promote][["c", "n", "proxy", "arm", "f1"]].to_dict("records"))
        print(e[~e.proxy.str.startswith("exact")].sort_values("f1").groupby(CELL).tail(1).round(3).to_string(index=False))
