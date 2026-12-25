"""Reads E09a, E09b or E09c against READING_RULE.md. Usage, from the repository root:

    PYTHONPATH=src python docs/backlog/E09a/columns.py E09a        # or E09b, E09c

Writes in docs/backlog/<ID>/: regime.csv (mean and 95 % interval per test and method), against.csv (R1: paired difference with
PC without proxy; R3: pair hidden minus full input), leaders.csv (R2), test_effect.csv (R4: GCM minus Fisher-z)."""
import sys
from pathlib import Path

import pandas as pd

from cei_ivae.proxy.common_analysis import bootstrap_ci

M = ["skel_f1", "skel_precision", "T_recall", "false_links", "C_linked", "O_linked", "C_linked_share", "O_linked_share", "missed",
     "span_r2_pair", "leak_nonadj", "cpdag_shd", "seconds"]
CI = ("skel_f1", "false_links", "T_recall")


def method(r):
    if r.kind in ("none", "oracle"):
        return {"none": "PC", "oracle": "PC given H"}[r.kind]
    return f"{r.kind} {'full' if r.encoder == 'insample' else 'hidden'}"


def boot(x):
    lo, hi = bootstrap_ci(x.to_numpy(), x.index.to_numpy())
    return float(x.mean()), lo, hi


def verdict(lo, hi):
    return "helps" if lo > 0 else "hurts" if hi < 0 else "unclear"


def main(task):
    out = Path("docs/backlog") / task
    d = pd.read_csv(f"results/backlog/{task}/runs.csv").copy()
    d["false_links"] = d.C_linked + d.O_linked
    d["missed"] = d.skel_fn
    d["method"] = d.apply(method, axis=1)
    assert d.hidden_children.nunique() == 1 and set(d.n_used) == {1000} and set(d.mechanism) == {"mlp"}
    assert set(d.learner) == {"pc_always"} and set(d.correction) == {"none"} and d.data_seed.nunique() == 20
    assert not d.duplicated(["dataset_id", "ci_test", "method"]).any() and len(d) == 20 * 10 * 2, "incomplete"
    w = {m: d.pivot(index=["ci_test", "data_seed"], columns="method", values=m) for m in M}
    tests, methods = ["gcm", "fisherz"], list(w["skel_f1"].columns)
    learned = [m for m in methods if m not in ("PC", "PC given H")]

    rows = []
    for t in tests:
        for m in methods:
            r = dict(test=t, method=m, worlds=int(w["skel_f1"].loc[t, m].notna().sum()))
            for k in M:
                r[k] = w[k].loc[t, m].mean()
                if k in CI:
                    _, r[f"{k}_lo"], r[f"{k}_hi"] = boot(w[k].loc[t, m])
            rows.append(r)
    reg = pd.DataFrame(rows)
    reg.round(4).to_csv(out / "regime.csv", index=False)

    rows = []
    for t in tests:
        F, L, R = (w[k].loc[t] for k in CI)
        for m in learned:
            r = dict(test=t, method=m)
            for nm, W in (("f1", F), ("false", L), ("recall", R)):
                r[f"{nm}_vs_pc"], r[f"{nm}_vs_pc_lo"], r[f"{nm}_vs_pc_hi"] = boot(W[m] - W["PC"])
            r["worlds_above_pc"] = int((F[m] > F["PC"]).sum())
            r["R1_against_pc"] = verdict(r["f1_vs_pc_lo"], r["f1_vs_pc_hi"])
            if m.endswith("hidden"):
                full = m.replace("hidden", "full")
                r["f1_vs_full"], r["f1_vs_full_lo"], r["f1_vs_full_hi"] = boot(F[m] - F[full])
                r["R3_hiding"] = verdict(r["f1_vs_full_lo"], r["f1_vs_full_hi"])
            rows.append(r)
    ag = pd.DataFrame(rows)
    ag.round(4).to_csv(out / "against.csv", index=False)

    rows = []
    for t in tests:
        F = w["skel_f1"].loc[t].drop(columns="PC given H")
        o = F.mean().sort_values(ascending=False).index
        g, lo, hi = boot(F[o[0]] - F[o[1]])
        rows.append(dict(test=t, leader=o[0], f1=F[o[0]].mean(), runner_up=o[1], f1_runner_up=F[o[1]].mean(), gap=g, gap_lo=lo,
                         gap_hi=hi, clear=lo > 0, pc=F["PC"].mean(), pc_given_h=w["skel_f1"].loc[t, "PC given H"].mean()))
    pd.DataFrame(rows).round(4).to_csv(out / "leaders.csv", index=False)

    rows = []
    for m in methods:
        r = dict(method=m)
        for k in CI:
            r[k], r[f"{k}_lo"], r[f"{k}_hi"] = boot(w[k].loc["gcm", m] - w[k].loc["fisherz", m])
        r["R4_gcm"] = verdict(r["skel_f1_lo"], r["skel_f1_hi"])
        rows.append(r)
    pd.DataFrame(rows).round(4).to_csv(out / "test_effect.csv", index=False)

    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 200)
    print(reg[["test", "method", "skel_f1", "skel_f1_lo", "skel_f1_hi", "skel_precision", "T_recall", "C_linked", "O_linked", "span_r2_pair",
               "leak_nonadj", "seconds"]].round(3).to_string(index=False))
    print(ag[["test", "method", "f1_vs_pc", "f1_vs_pc_lo", "f1_vs_pc_hi", "worlds_above_pc", "R1_against_pc", "f1_vs_full",
              "f1_vs_full_lo", "f1_vs_full_hi", "R3_hiding"]].round(3).to_string(index=False))
    print(pd.DataFrame(pd.read_csv(out / "leaders.csv")).T)
    print(pd.read_csv(out / "test_effect.csv").round(3).to_string(index=False))
    print("timeouts", int(d.timeout.sum()), "| rows", len(d), "| worlds", d.world_id.nunique(), "| true links", d.n_pairs_T.mean(),
          "| C pairs", d.n_pairs_C.mean(), "| O pairs", d.n_pairs_O.mean())


if __name__ == "__main__":
    main(sys.argv[1])
