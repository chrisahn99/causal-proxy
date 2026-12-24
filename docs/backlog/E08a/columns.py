"""Reads E08a, E08b or E08c against READING_RULE.md. Usage, from the repository root:

    PYTHONPATH=src python docs/backlog/E08a/columns.py E08a        # or E08b, E08c

Writes in docs/backlog/<ID>/: regime.csv (mean and 95 % interval per method and N), against.csv (paired differences with
PC without proxy, with the same proxy uncorrected and with LRpS + GES; rules R1 and R3), leaders.csv (R2), more_data.csv (R4)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cei_ivae.proxy.common_analysis import bootstrap_ci

RECALL_LOSS = 0.02                                   # as in signed_analysis.py
M = ["skel_f1", "skel_precision", "T_recall", "false_links", "C_linked", "O_linked", "C_linked_share", "O_linked_share",
     "span_r2_pair", "leak_nonadj", "cpdag_shd"]


def method(r):
    if r.learner == "lrps_ges":
        return "LRpS + GES"
    if r.kind in ("none", "oracle"):
        return {"none": "PC", "oracle": "PC given H"}[r.kind]
    return f"{r.kind} {'full' if r.encoder == 'insample' else 'hidden'}|{r.correction}"


def load(task):
    d = pd.read_csv(f"results/backlog/{task}/runs.csv")
    d["false_links"] = d.C_linked + d.O_linked
    d = d[~((d.encoder == "insample") & (d.correction == "posterior"))]      # identical to naive (checked in main)
    d["method"] = d.apply(method, axis=1)
    return d


def boot(x):
    lo, hi = bootstrap_ci(x.to_numpy(), x.index.to_numpy())
    return float(x.mean()), lo, hi


def main(task):
    out = Path("docs/backlog") / task
    raw = pd.read_csv(f"results/backlog/{task}/runs.csv")
    a = raw[(raw.encoder == "insample") & raw.correction.isin(["naive", "posterior"])]
    p = a.pivot_table(index=["dataset_id", "proxy"], columns="correction", values=["skel_tp", "C_linked", "O_linked"])
    assert all((p[c]["naive"] == p[c]["posterior"]).all() for c in ("skel_tp", "C_linked", "O_linked"))
    d = load(task)
    assert d.hidden_children.nunique() == 1 and not d.duplicated(["dataset_id", "method"]).any()
    n_methods = d.method.nunique()
    assert (d.groupby("dataset_id").size() == n_methods).all(), "a world misses a method"
    w = {m: d.pivot(index=["n_used", "data_seed"], columns="method", values=m) for m in M}
    ns, learned = sorted(d.n_used.unique()), [m for m in w["skel_f1"].columns if "|" in m]

    rows = []
    for n in ns:
        for m in w["skel_f1"].columns:
            r = dict(n=n, method=m, worlds=int(w["skel_f1"].loc[n, m].notna().sum()))
            for k in M:
                x = w[k].loc[n, m]
                r[k] = x.mean()
                if k in ("skel_f1", "false_links", "T_recall"):
                    r[f"{k}_lo"], r[f"{k}_hi"] = boot(x)[1:]
            rows.append(r)
    pd.DataFrame(rows).round(4).to_csv(out / "regime.csv", index=False)

    rows = []
    for n in ns:
        F, L, R = (w[k].loc[n] for k in ("skel_f1", "false_links", "T_recall"))
        for m in learned:
            base = m.split("|")[0] + "|none"
            r = dict(n=n, method=m)
            for nm, x in (("f1_vs_pc", F[m] - F["PC"]), ("f1_vs_lrps", F[m] - F["LRpS + GES"]), ("f1_vs_none", F[m] - F[base]),
                          ("false_vs_none", L[m] - L[base]), ("recall_vs_none", R[m] - R[base])):
                r[nm], r[f"{nm}_lo"], r[f"{nm}_hi"] = boot(x)
            r["worlds_above_pc"] = int((F[m] > F["PC"]).sum())
            r["against_pc"] = "helps" if r["f1_vs_pc_lo"] > 0 else "hurts" if r["f1_vs_pc_hi"] < 0 else "unclear"
            r["promoted"] = bool(m != base and r["false_vs_none_hi"] < 0 and r["recall_vs_none"] >= -RECALL_LOSS
                                 and r["f1_vs_lrps_hi"] >= 0)
            rows.append(r)
    ag = pd.DataFrame(rows)
    ag["remedy_for_column"] = ag.groupby("method").promoted.transform("all")
    ag.round(4).to_csv(out / "against.csv", index=False)

    rows = []
    for n in ns:
        F = w["skel_f1"].loc[n].drop(columns="PC given H")
        o = F.mean().sort_values(ascending=False).index
        g, lo, hi = boot(F[o[0]] - F[o[1]])
        b = [m for m in o if "|" in m][0]
        rows.append(dict(n=n, leader=o[0], f1=F[o[0]].mean(), runner_up=o[1], f1_runner_up=F[o[1]].mean(), gap=g, gap_lo=lo,
                         gap_hi=hi, clear=lo > 0, best_learned=b, f1_best_learned=F[b].mean(), pc=F["PC"].mean(),
                         pc_given_h=w["skel_f1"].loc[n, "PC given H"].mean()))
    pd.DataFrame(rows).round(4).to_csv(out / "leaders.csv", index=False)

    rows = []
    for m in w["skel_f1"].columns:
        r = dict(method=m)
        for k in ("skel_f1", "false_links", "T_recall"):
            r[k], r[f"{k}_lo"], r[f"{k}_hi"] = boot(w[k].loc[ns[-1], m] - w[k].loc[ns[0], m])
        rows.append(r)
    pd.DataFrame(rows).round(4).to_csv(out / "more_data.csv", index=False)

    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 200)
    t = pd.read_csv(out / "regime.csv")
    for k in ("skel_f1", "false_links", "C_linked", "O_linked", "T_recall"):
        print(f"\n{k}\n", t.pivot(index="method", columns="n", values=k).round(2 if k != "T_recall" else 3))
    print(ag.pivot(index="method", columns="n", values="against_pc"))
    print(ag[ag.promoted][["n", "method", "f1_vs_lrps", "f1_vs_lrps_lo", "f1_vs_lrps_hi", "remedy_for_column"]])
    print(pd.read_csv(out / "leaders.csv").T)
    print(pd.read_csv(out / "more_data.csv").iloc[:, :4])
    print("timeouts", int(raw.timeout.sum()), "| rows", len(raw), "| datasets", raw.dataset_id.nunique(), "| worlds", raw.world_id.nunique())


if __name__ == "__main__":
    main(sys.argv[1])
