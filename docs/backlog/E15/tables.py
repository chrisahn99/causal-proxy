"""E15 tables: applies READING_RULE.md.   PYTHONPATH=src python docs/backlog/E15/tables.py

Reads results/backlog/E15 (official sweep, plus controls/). Writes rules.csv, sweep_means.csv, worlds.csv, controls_means.csv, pure.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

from cei_ivae.proxy.signed_analysis import boot, boot_ratio

ROOT, OUT = Path(__file__).resolve().parents[3], Path(__file__).parent
RES = ROOT / "results/backlog/E15"
rules = []


def add(rule, source, proxy, c, met, stat, b, **kw):
    rules.append(dict(rule=rule, source=source, proxy=proxy, c=c, statistic=stat, **b, met=met, **kw))


# official sweep
r = pd.read_csv(RES / "runs.csv").copy()
assert len(r) == 300 and not r.timeout.any()
r["arm"] = np.where(r.kind == "none", "none", r.kind + "|" + r.encoder.map({"insample": "full", "crossfit": "split"}))
r["false_links"] = r.C_linked + r.O_linked
r = r.rename(columns={"hidden_children": "c", "data_seed": "seed"})
M = ["skel_f1", "T_recall", "T_missed", "C_linked", "O_linked", "false_links", "leak_edges", "leak_nonadj", "span_r2"]
r[["c", "seed", "arm", *M]].sort_values(["c", "arm", "seed"]).to_csv(OUT / "worlds.csv", index=False, float_format="%.5g")
g = r.groupby(["c", "arm"])[M]
t = g.mean().join(g.sem().add_suffix("_sem"))
t["worlds"] = g.size()
t.reset_index().to_csv(OUT / "sweep_means.csv", index=False, float_format="%.5g")
W = r.pivot(index=["c", "seed"], columns="arm")
for p in ("pca", "ivae"):
    for c in (4, 10, 18):
        full, split = (W.loc[c].xs(f"{p}|{a}", axis=1, level="arm") for a in ("full", "split"))
        b = boot_ratio(split.false_links, full.false_links)
        add("X1", "sweep", p, c, b["lo"] > .9, "false links, split / full", b)
        b = boot(split.skel_f1 - full.skel_f1)
        add("X2", "sweep", p, c, b["lo"] >= -.05 and b["hi"] <= .05, "F1, split - full", b)
        for m in ("T_missed", "C_linked", "O_linked", "leak_edges", "leak_nonadj", "span_r2"):
            add("-", "sweep", p, c, None, f"{m}, split - full", boot(split[m] - full[m]))

# added checks
k = pd.concat([pd.read_csv(f) for f in sorted((RES / "controls").glob("c*.csv.gz"))])
assert len(k) == 60 * 9
k["arm"] = k.arm.str.replace("crossfit", "split")
k["false_links"] = k.C_linked + k.O_linked
KM = ["skel_f1", "T_recall", "C_linked", "O_linked", "false_links", "signed_C", "negative_C", "abs_C", "reject_C", "abs_O", "reject_O",
      "leak_edges", "leak_nonadj", "span_r2_pair", "same_block_r2", "edges_changed"]
k.groupby(["c", "arm"])[KM].mean().reset_index().to_csv(OUT / "controls_means.csv", index=False, float_format="%.5g")
V = k.pivot(index=["c", "seed"], columns="arm")
for p in ("pca", "ivae"):
    for c in (4, 10, 18):
        X = {a: V.loc[c].xs(f"{p}|{a}", axis=1, level="arm") for a in ("full", "split", "lpo")}
        b = boot_ratio(X["split"].abs_C, X["full"].abs_C)
        add("X3", "checks", p, c, b["lo"] > .9, "|leftover| of C pairs, split / full", b)
        add("-", "checks", p, c, None, "signed leftover of C pairs, split - full", boot(X["split"].signed_C - X["full"].signed_C))
        d = X["lpo"].signed_C - X["full"].signed_C
        add("X4", "checks", p, c, (d > 0).mean() >= .9, "signed leftover of C pairs, lpo - full", boot(d), share_up=(d > 0).mean())
        # the checks rebuild the two encoders of the sweep: same graphs?
        for a in ("full", "split"):
            s = W.loc[c].xs(f"{p}|{a}", axis=1, level="arm")
            assert (s.skel_f1 - X[a].skel_f1).abs().max() < 1e-9, (p, c, a)
        if p == "ivae":
            s1 = V.loc[c].xs("ivae|full, seed 1", axis=1, level="arm")
            for m in ("skel_f1", "abs_C", "signed_C", "false_links", "T_recall"):
                f = X["full"][m]
                add("noise", "checks", p, c, None, f"{m}, retrained - full", boot(s1[m] - f), mean_abs=(s1[m] - f).abs().mean())
                add("noise", "checks", p, c, None, f"{m}, split - full", boot(X["split"][m] - f), mean_abs=(X["split"][m] - f).abs().mean())
z = pd.concat([pd.read_csv(f) for f in sorted((RES / "controls").glob("pure*.csv.gz"))])
assert len(z) == 36 * 200
zz = z.groupby(["c", "n", "encoder", "seed"])[["signed", "reject"]].mean().reset_index()
rows = []
for (c, n, e), h in zz.groupby(["c", "n", "encoder"]):
    b = boot(h.signed)
    rows.append(dict(c=c, n=n, encoder=e, theory=-1 / (c - 1), **b, reject=h.reject.mean()))
    if n == 5000 and e == "crossfit":
        add("X5", "checks", "pca", c, abs(b["mean"] + 1 / (c - 1)) <= .005, "signed leftover, pure children", b)
pd.DataFrame(rows).to_csv(OUT / "pure.csv", index=False, float_format="%.5g")
R = pd.DataFrame(rules)
R.to_csv(OUT / "rules.csv", index=False, float_format="%.5g")
with pd.option_context("display.width", 220, "display.max_rows", 300, "display.max_columns", 40):
    print(R[R.rule.str.startswith("X")].round(4).to_string(index=False))
    print(R[~R.rule.str.startswith("X")].round(4).to_string(index=False))
    print(pd.read_csv(OUT / "controls_means.csv").round(3).to_string(index=False))
    print(pd.DataFrame(rows).round(4).to_string(index=False))
