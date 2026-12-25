"""Reads E13 against READING_RULE.md. Usage, from the repository root:

    PYTHONPATH=src python docs/backlog/E13/columns.py

Writes in docs/backlog/E13/: regime.csv (mean and 95 % interval per proxy, correction and k), wrong_k.csv (R1, R2: wrong k minus true k),
survival.csv (R3: verdicts at each k), size.csv (R4), why.csv (recovery, leakage, links), rerun.csv (R0: against E08b),
against_pc.csv (every row minus PC without proxy; added after seeing the results)."""
from pathlib import Path

import numpy as np
import pandas as pd

from cei_ivae.proxy.common_analysis import bootstrap_ci

ROOT, OUT = Path("results/backlog/E13"), Path("docs/backlog/E13")
NAME = {"none": "as trained", "naive": "variance", "posterior": "calibrated", "half": "half"}
K, Q, SMALL = {"q-1": 2, "q": 3, "q+2": 5}, 3, 0.02
KEYS = ["proxy", "correction", "k"]


def boot(x):
    lo, hi = bootstrap_ci(x.to_numpy(), x.index.to_numpy())
    return dict(diff=float(x.mean()), lo=float(lo), hi=float(hi), wins=int((x > 0).sum()), losses=int((x < 0).sum()))


def word(r):
    return "helps" if r["lo"] > 0 else "hurts" if r["hi"] < 0 else "unclear"


def load():
    d = pd.read_csv(ROOT / "runs.csv")
    d["false_links"] = d.C_linked + d.O_linked
    pc = d[d.kind == "none"].set_index("data_seed")
    d = d[d.kind != "none"].copy()
    assert (d.k == d.k_requested.map(K)).all() and (d.q == Q).all()
    full = d.encoder == "insample"
    p = d[full & d.correction.isin(["naive", "posterior"])].pivot(index=["job_id"], columns="correction", values=["skel_tp", "C_linked", "O_linked"])
    assert all((p[c]["naive"] == p[c]["posterior"]).all() for c in ("skel_tp", "C_linked", "O_linked")), "full: naive != posterior"
    d = d[~(full & (d.correction == "posterior"))]
    d["proxy"] = d.kind + np.where(d.encoder == "insample", " full", " hidden")
    d["correction"] = d.correction.map(NAME)
    assert not d.duplicated([*KEYS, "data_seed"]).any() and (d.groupby(KEYS).size() == 20).all() and len(pc) == 20
    return d, pc


def rerun():
    """R0: the jobs shared with E08b must give the same graphs."""
    old, new, rows = Path("results/backlog/E08b/adj"), ROOT / "adj", []
    for f in sorted(new.glob("*.npz")):
        if (old / f.name).exists():
            a, b = np.load(f), np.load(old / f.name)
            for key in a.files:
                if key in b.files:
                    A, B = a[key], b[key]
                    rows.append(dict(kind=f.stem.split("__")[1].split("_")[0], graphs=1, identical=int((A == B).all()),
                                     same_skeleton=int((((A + A.T) > 0) == ((B + B.T) > 0)).all())))
    return pd.DataFrame(rows).groupby("kind").sum().reset_index()


def main():
    d, pc = load()
    F, L, R = (d.pivot(index="data_seed", columns=KEYS, values=k) for k in ("skel_f1", "false_links", "T_recall"))
    rr = rerun()

    cols = ["skel_f1", "skel_precision", "T_recall", "false_links", "C_linked", "O_linked", "T_missed", "cpdag_shd"]
    rows = []
    for key, h in [(("PC, no proxy", "as trained", 0), pc.reset_index()), *d.groupby(KEYS)]:
        h = h.set_index("data_seed")
        r = dict(zip(KEYS, key), worlds=len(h))
        for m in cols:
            r[m] = h[m].mean()
            if m in ("skel_f1", "T_recall", "false_links"):
                b = boot(h[m])
                r[f"{m}_lo"], r[f"{m}_hi"] = b["lo"], b["hi"]
        rows.append(r)
    reg = pd.DataFrame(rows)

    pairs = list(dict.fromkeys((p, c) for p, c, _ in F.columns))
    wk = []
    for p, c in pairs:
        for k in (2, 5):
            b = boot(F[p, c, k] - F[p, c, Q])
            r = dict(rule="R1" if c == "as trained" else "R2", proxy=p, correction=c, k=k, f1_true_k=F[p, c, Q].mean(), f1=F[p, c, k].mean(), **b)
            r["verdict"] = word(b) + (" (small)" if word(b) != "unclear" and abs(b["diff"]) < SMALL else "")
            for nm, W in (("false_links", L), ("recall", R)):
                q = boot(W[p, c, k] - W[p, c, Q])
                r.update({nm: q["diff"], f"{nm}_lo": q["lo"], f"{nm}_hi": q["hi"]})
            wk.append(r)
    wk = pd.DataFrame(wk)

    sv = []
    for p, c in pairs:
        r = dict(rule="R3a" if c == "as trained" else "R3b", proxy=p, correction=c, against="PC, no proxy" if c == "as trained" else "same proxy as trained")
        for k in (2, 3, 5):
            b = boot(F[p, c, k] - (pc.skel_f1 if c == "as trained" else F[p, "as trained", k]))
            r.update({f"diff_k{k}": b["diff"], f"lo_k{k}": b["lo"], f"hi_k{k}": b["hi"], f"verdict_k{k}": word(b)})
        for k in (2, 5):
            a, b = r[f"verdict_k{k}"], r["verdict_k3"]
            r[f"survives_k{k}"] = "yes" if a == b else "to or from unclear" if "unclear" in (a, b) else "REVERSED"
        sv.append(r)
    sv = pd.DataFrame(sv)

    sz = []
    for e in ("pca", "fa", "ivae"):
        ch = {(i, k): (F[f"{e} {i}", "as trained", k] - F[f"{e} {i}", "as trained", Q]).mean() for i in ("full", "hidden") for k in (2, 5)}
        (i, k), v = max(ch.items(), key=lambda t: abs(t[1]))
        sz.append(dict(encoder=e, largest_k_change=v, where=f"{i}, k = {k}", full_to_hidden=(F[f"{e} hidden", "as trained", Q] - F[f"{e} full", "as trained", Q]).mean(),
                       best_correction_change=max((F[f"{e} {i}", c, Q] - F[f"{e} {i}", "as trained", Q]).mean() for i in ("full", "hidden") for c in NAME.values() if (f"{e} {i}", c) in pairs and c != "as trained")))
    sz = pd.DataFrame(sz)
    ap = pd.DataFrame([dict(zip(KEYS, key), **b, verdict=word(b)) for key in F.columns for b in [boot(F[key] - pc.skel_f1)]])
    why = d[d.correction == "as trained"].groupby(["proxy", "k"])[["span_r2_pair", "span_r2_min", "z_from_h_r2", "leak_nonadj", "leak_edges", "C_linked", "O_linked", "T_missed"]].mean().reset_index()

    for t, name in ((reg, "regime"), (wk, "wrong_k"), (sv, "survival"), (sz, "size"), (why, "why"), (rr, "rerun"), (ap, "against_pc")):
        t.round(4).to_csv(OUT / f"{name}.csv", index=False)
    pd.set_option("display.width", 230, "display.max_columns", 60, "display.max_rows", 200, "display.max_colwidth", 60)
    t = reg.set_index(KEYS)
    for m in ("skel_f1", "false_links", "C_linked", "O_linked", "T_recall"):
        print(f"\n{m}\n", t[m].unstack("k").round(3))
    print(wk[["rule", "proxy", "correction", "k", "f1_true_k", "f1", "diff", "lo", "hi", "wins", "losses", "verdict", "false_links", "recall"]].round(3).to_string())
    print(sv.round(3).to_string()), print(sz.round(3)), print(why.round(3)), print(rr)
    print(ap.groupby("k").verdict.value_counts().unstack(fill_value=0))
    print("rows", len(pd.read_csv(ROOT / "runs.csv")), "| errors", len(list((ROOT / "errors").glob("*.txt"))))


if __name__ == "__main__":
    main()
