"""Reads E10 against READING_RULE.md. Usage, from the repository root:

    PYTHONPATH=src python docs/backlog/E10/columns.py

Writes in docs/backlog/E10/: regime.csv (coverage, mean and 95 % interval, time, per method and cell), leaders.csv (R1),
differences.csv (R2, R3, R4), marks.csv (what the FCI marks fall on), per_world.csv (every run), context.csv (E08 rows on the same worlds)."""
from pathlib import Path

import numpy as np
import pandas as pd

from cei_ivae.proxy import scoring
from cei_ivae.proxy.common_analysis import bootstrap_ci
from cei_ivae.proxy.generator import ProxyDataConfig, make_dataset
from cei_ivae.proxy.sweep import expand_jobs, load_config

ROOT, OUT = Path("results/backlog/E10"), Path("docs/backlog/E10")
CONFIG = "configs/backlog/E10_baselines_classical.yaml"
NAMES = {"fci": "FCI", "jci_fci": "JCI-FCI", "ges": "GES"}
CAP, MIN_WORLDS, N_WORLDS = 7200, 8, 10
METRICS = ["skel_f1", "skel_strict_f1", "proj_f1", "skel_precision", "T_recall", "false_links", "C_linked", "O_linked",
           "T_missed", "cpdag_shd", "ahp", "ahr"]
WITH_CI = ("skel_f1", "skel_strict_f1", "proj_f1", "false_links", "T_recall")


def boot(x):
    x = x.dropna()
    if not len(x):
        return np.nan, np.nan, np.nan
    lo, hi = bootstrap_ci(x.to_numpy(), x.index.to_numpy())
    return float(x.mean()), lo, hi


def load():
    d = pd.read_csv(ROOT / "runs.csv").copy()
    d["method"] = d.learner.map(NAMES)
    d["c"], d["n"] = d.hidden_children, d.n_used
    d["false_links"] = d.C_linked + d.O_linked
    d["status"] = np.where(d.timeout, "did not finish", "finished")
    assert not d.duplicated(["c", "n", "data_seed", "method"]).any()
    assert d.loc[~d.timeout, "skel_f1"].notna().all() and d.loc[d.timeout, "skel_f1"].isna().all()
    return d


def worst_case(a, b):
    """Range of the mean of a - b when a missing score is set to 0 or to 1 (both missing: -1 to 1)."""
    return float((a.fillna(0) - b.fillna(1)).mean()), float((a.fillna(1) - b.fillna(0)).mean())


def compare(a, b, bounded=True, words=("better", "worse")):
    """a - b, paired by world, with coverage; worst case only for scores in [0, 1]."""
    x = (a - b).dropna()
    m, lo, hi = boot(x)
    r = dict(diff=m, lo=lo, hi=hi, worlds=len(x), wins=int((x > 0).sum()), losses=int((x < 0).sum()))
    if len(x) < MIN_WORLDS:
        r["verdict"] = "no verdict (coverage)"
    else:
        r["verdict"] = words[0] if lo > 0 else words[1] if hi < 0 else "unclear"
        if len(x) < N_WORLDS and bounded:
            r["worst_lo"], r["worst_hi"] = worst_case(a, b)
            if r["verdict"] == words[0] and r["worst_lo"] <= 0 or r["verdict"] == words[1] and r["worst_hi"] >= 0:
                r["verdict"] += " on finished worlds, not in the worst case"
    return r


def marks_table():
    """Where the `<->` marks and the o-o marks of the FCI graphs fall; also recounts the scores from the saved graphs."""
    runs = load().set_index(["dataset_id", "learner"])
    rows = []
    for job in expand_jobs(load_config(CONFIG)):
        f = ROOT / "adj" / f"{job['job_id']}.npz"
        z = np.load(f)
        ds = make_dataset(ProxyDataConfig(**job["data"]), job["data_seed"])
        cl = scoring.pair_classes(ds.truth)
        i, j = np.triu_indices(len(ds.truth.names), 1)
        for key in z.files:
            learner = key.split("|")[0]
            if key.endswith("|marks"):
                continue
            A = z[key]
            row = runs.loc[(job["dataset_id"], learner)]
            link = (A[i, j] != 0) | (A[j, i] != 0)
            r = dict(c=job["data"]["hidden_children"], n=len(ds.X), seed=job["data_seed"], method=NAMES[learner])
            if key + "|marks" in z.files:
                M = z[key + "|marks"]
                a, b = M[i, j], M[j, i]                            # marks at i and at j
                bid, oo = (a == 1) & (b == 1), (a == 2) & (b == 2)
                for nm, k in (("bidirected", bid), ("circle_circle", oo), ("other_link", link & ~bid & ~oo)):
                    r.update({f"{nm}_{t}": int((k & cl[t]).sum()) for t in "TCO"})
                link = link & ~bid
                rows.append(r)
            r.update({f"pairs_{t}": int(cl[t].sum()) for t in "TCO"})
            tp, fp, fn = int((link & cl["T"]).sum()), int((link & ~cl["T"]).sum()), int((~link & cl["T"]).sum())
            assert np.isclose(2 * tp / (2 * tp + fp + fn), row.skel_f1), (job["job_id"], learner)      # independent recount
            assert fp == row.false_links and fn == row.T_missed
    return pd.DataFrame(rows)


def context(worlds):
    """PC, PC given H, LRpS + GES and the iVAE rows of E08 on the same worlds (seeds 0-9). Not used by any verdict."""
    e8 = pd.concat([pd.read_csv(f"results/backlog/{t}/runs.csv") for t in ("E08a", "E08b")])
    e8 = e8[e8.dataset_id.isin(worlds)].copy()
    lab = {("none", "insample", "pc_always", "none"): "PC", ("oracle", "insample", "pc_always", "none"): "PC given H",
           ("none", "insample", "lrps_ges", "none"): "LRpS + GES",
           ("ivae", "insample", "pc_always", "none"): "iVAE full, as trained",
           ("ivae", "lpo_blocks", "pc_always", "none"): "iVAE hidden, as trained"}
    e8["method"] = [lab.get(k) for k in zip(e8.kind, e8.encoder, e8.learner, e8.correction)]
    e8 = e8.dropna(subset=["method"])
    e8["false_links"], e8["c"], e8["n"] = e8.C_linked + e8.O_linked, e8.hidden_children, e8.n_used
    return e8


def summary(d, cells):
    rows = []
    for c, n in cells:
        for m in d.method.unique():
            h = d[(d.c == c) & (d.n == n) & (d.method == m)].set_index("data_seed")
            if not len(h):
                if m == "GES":
                    rows.append(dict(c=c, n=n, method=m, status="not run (excluded by the config)", planned=0, finished=0))
                continue
            ok = h[~h.timeout.astype(bool)]
            r = dict(c=c, n=n, method=m, planned=len(h), finished=len(ok),
                     status="complete" if len(ok) == len(h) else f"{len(h) - len(ok)} did not finish")
            for k in METRICS:
                if k in ok:
                    r[k] = ok[k].mean()
                    if k in WITH_CI:
                        r[f"{k}_lo"], r[f"{k}_hi"] = boot(ok[k])[1:]
            f = h.skel_f1
            r["f1_if_missing_0"], r["f1_if_missing_1"] = f.fillna(0).mean(), f.fillna(1).mean()
            r["seconds_median"], r["seconds_max"] = h.seconds.median(), h.seconds.max()
            rows.append(r)
    return pd.DataFrame(rows).dropna(axis=1, how="all")


def main():
    d = load()
    cells = sorted({(int(c), int(n)) for c, n in zip(d.c, d.n)})
    keep = ["c", "n", "data_seed", "method", "status", "seconds", *METRICS, "learner_n_bidirected"]
    d[keep].sort_values(keep[:4]).round(4).to_csv(OUT / "per_world.csv", index=False)
    reg = summary(d, cells)
    reg.round(4).to_csv(OUT / "regime.csv", index=False)

    W = {k: d.pivot(index=["c", "n", "data_seed"], columns="method", values=k) for k in ("skel_f1", "proj_f1", "false_links", "T_recall")}
    lead, diff = [], []
    for c, n in cells:
        F, G = W["skel_f1"].loc[c, n].dropna(axis=1, how="all"), W["proj_f1"].loc[c, n]
        same = F.dropna()                                   # ranked on the worlds that every method finished
        o = same.mean().sort_values(ascending=False, kind="stable").index
        r = compare(F[o[0]], F[o[1]])
        lead.append(dict(c=c, n=n, leader=o[0], f1=same[o[0]].mean(), runner_up=o[1], f1_runner_up=same[o[1]].mean(), **r))
        pairs = [("R2", "JCI-FCI", "FCI")] + [("R1 pairs", "GES", m) for m in ("FCI", "JCI-FCI") if "GES" in F]
        for rule, a, b in pairs:
            diff.append(dict(rule=rule, c=c, n=n, what=f"F1, {a} minus {b}", **compare(F[a], F[b])))
        for m in ("FCI", "JCI-FCI"):
            diff.append(dict(rule="R3", c=c, n=n, what=f"F1, {m}: <-> as no link minus as link", **compare(F[m], G[m])))
    for c in sorted(d.c.unique()):
        for m in NAMES.values():
            for k, nm in (("skel_f1", "F1"), ("false_links", "false links"), ("T_recall", "T-recall")):
                P = W[k].loc[c].unstack("n")[m]
                if P[5000].notna().any():
                    diff.append(dict(rule="R4", c=c, n="5000-1000", what=f"{nm}, {m}: N = 5000 minus 1000",
                                     **compare(P[5000], P[1000], bounded=k != "false_links", words=("up", "down"))))
    lead, diff = pd.DataFrame(lead), pd.DataFrame(diff)
    lead.round(4).to_csv(OUT / "leaders.csv", index=False)
    diff.round(4).to_csv(OUT / "differences.csv", index=False)

    mk = marks_table()
    mk = mk.groupby(["c", "n", "method"]).agg(worlds=("seed", "size"), **{k: (k, "mean") for k in mk.columns[4:]}).reset_index()
    mk.round(3).to_csv(OUT / "marks.csv", index=False)

    ctx = context(set(d.dataset_id))
    rows = []
    for (c, n, m), h in ctx.groupby(["c", "n", "method"]):
        h = h.set_index("data_seed")
        r = dict(c=c, n=n, method=m, worlds=len(h))
        r["skel_f1"], r["skel_f1_lo"], r["skel_f1_hi"] = boot(h.skel_f1)
        r.update({k: h[k].mean() for k in ("T_recall", "false_links", "C_linked", "O_linked", "T_missed")})
        for b in NAMES.values():                             # paired gap: baseline minus this E08 row
            x = d[(d.c == c) & (d.n == n) & (d.method == b)].set_index("data_seed").skel_f1
            if x.notna().any():
                q = compare(x, h.skel_f1)
                if b != "GES":                               # same gap with <-> counted as a link
                    g = d[(d.c == c) & (d.n == n) & (d.method == b)].set_index("data_seed").proj_f1
                    g = compare(g, h.skel_f1)
                    r.update({f"{b} lenient minus it": g["diff"], f"{b} lenient lo": g["lo"], f"{b} lenient hi": g["hi"],
                              f"{b} lenient verdict": g["verdict"]})
                r.update({f"{b} minus it": q["diff"], f"{b} lo": q["lo"], f"{b} hi": q["hi"], f"{b} worlds": q["worlds"], f"{b} verdict": q["verdict"]})
        rows.append(r)
    pd.DataFrame(rows).round(4).to_csv(OUT / "context.csv", index=False)

    print(diff[diff.rule == "R3"].to_string())
    pd.set_option("display.width", 230, "display.max_columns", 60, "display.max_rows", 200, "display.max_colwidth", 60)
    print(reg.round(3).to_string()), print(lead.round(3).to_string()), print(diff.round(3).to_string())
    print(mk.round(2).to_string()), print(pd.DataFrame(rows).round(3).to_string())
    print("rows", len(d), "| timeouts", int(d.timeout.sum()), "| errors", len(list((ROOT / "errors").glob("*.txt"))))


if __name__ == "__main__":
    main()
