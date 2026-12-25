"""Reads E11 against READING_RULE.md. Usage, from the repository root (after marks.py):

    PYTHONPATH=src python docs/backlog/E11/columns.py

Writes in docs/backlog/E11/: per_world.csv, regime.csv (mean and 95 % interval per c), differences.csv (R1, R2), marks.csv (where the
marks fall, R2; directions, R3), context.csv (E09 rows on the same worlds, with the paired gap to CAM-UV)."""
from pathlib import Path

import numpy as np
import pandas as pd

from cei_ivae.proxy.common_analysis import bootstrap_ci
from cei_ivae.proxy.generator import ProxyDataConfig, make_dataset
from cei_ivae.proxy.scoring import pair_classes
from cei_ivae.proxy.sweep import expand_jobs, load_config

ROOT, OUT = Path("results/backlog/E11"), Path("docs/backlog/E11")
CONFIG = "configs/backlog/E11_baseline_camuv.yaml"
MIN_WORLDS, N_WORLDS = 8, 10
SCORES = ["skel_f1", "lenient_f1", "skel_precision", "T_recall", "false_links", "C_linked", "O_linked", "T_missed", "direction_share",
          "ahp", "ahr", "cset_precision", "cset_recall", "cset_f1"]
COUNTS = ["arrows", "two_way", "marked", "marked_T", "marked_C", "marked_O", "unseen_T", "pairs_T", "pairs_C", "pairs_O"]


def boot(x):
    x = x.dropna()
    if not len(x):
        return np.nan, np.nan, np.nan
    lo, hi = bootstrap_ci(x.to_numpy(), x.index.to_numpy())
    return float(x.mean()), float(lo), float(hi)


def compare(a, b, words=("rises", "falls"), bounded=True):
    x = (a - b).dropna()
    m, lo, hi = boot(x)
    v = words[0] if lo > 0 else words[1] if hi < 0 else "unclear"
    if len(x) < MIN_WORLDS:
        v = "no verdict (coverage)"
    elif len(x) < N_WORLDS and bounded and v != "unclear":
        w = (a.fillna(0) - b.fillna(1)).mean() if v == words[0] else (a.fillna(1) - b.fillna(0)).mean()
        if (w <= 0) if v == words[0] else (w >= 0):
            v += " on finished worlds, not in the worst case"
    return dict(diff=m, lo=lo, hi=hi, worlds=len(x), wins=int((x > 0).sum()), losses=int((x < 0).sum()), verdict=v)


def f1(link, T):
    tp = (link & T).sum()
    return 2 * tp / (link.sum() + T.sum())


def per_world():
    """One row per world. F1 and the counts are recounted from the saved graphs and must equal the official columns."""
    runs = pd.read_csv(ROOT / "runs.csv").set_index("job_id")
    rows = []
    for job in expand_jobs(load_config(CONFIG)):
        r = runs.loc[job["job_id"]]
        row = dict(c=job["data"]["hidden_children"], data_seed=job["data_seed"], dataset_id=job["dataset_id"], seconds=r.seconds,
                   status="did not finish" if r.timeout else "finished")
        if not r.timeout:
            z = np.load(ROOT / "adj" / f"{job['job_id']}.npz")
            A = z[z.files[0]]
            again = np.load(ROOT / "marks" / f"{job['job_id']}.npz")
            ds = make_dataset(ProxyDataConfig(**job["data"]), job["data_seed"])
            cl, D = pair_classes(ds.truth), np.asarray(ds.truth.D)
            i, j = np.triu_indices(len(A), 1)
            link, mark, T = (A[i, j] + A[j, i]) > 0, again["pairs"][i, j] > 0, cl["T"]
            assert not (link & mark).any()
            assert np.isclose(f1(link, T), r.skel_f1) and (link & cl["C"]).sum() == r.C_linked and (link & cl["O"]).sum() == r.O_linked
            tl = link & T
            one_way = tl & (A[i, j] != A[j, i])
            row.update({k: r[k] for k in SCORES if k in r.index}, false_links=r.C_linked + r.O_linked,
                       lenient_f1=f1(link | mark, T), same_arrows=bool((A == again["adj"]).all()),
                       direction_share=(A[i, j] == D[i, j])[one_way].mean() if one_way.any() else np.nan,
                       arrows=int(link.sum()), two_way=int((A[i, j] * A[j, i]).sum()), marked=int(mark.sum()),
                       unseen_T=int((T & ~link & ~mark).sum()),
                       **{f"marked_{k}": int((mark & cl[k]).sum()) for k in "TCO"}, **{f"pairs_{k}": int(cl[k].sum()) for k in "TCO"})
        rows.append(row)
    return pd.DataFrame(rows)


def context(w):
    e9 = pd.concat([pd.read_csv(f"results/backlog/E09{t}/runs.csv") for t in "abc"])
    e9 = e9[e9.dataset_id.isin(set(w.dataset_id)) & (e9.ci_test == "gcm")]
    lab = {("none", "insample"): "PC", ("oracle", "insample"): "PC given H", ("ivae", "insample"): "iVAE full, as trained",
           ("ivae", "lpo_blocks"): "iVAE hidden, as trained"}
    e9 = e9.assign(method=[lab.get(k) for k in zip(e9.kind, e9.encoder)], false_links=e9.C_linked + e9.O_linked).dropna(subset=["method"])
    rows = []
    for (c, m), h in e9.groupby(["hidden_children", "method"]):
        h, x = h.set_index("data_seed"), w[w.c == c].set_index("data_seed")
        assert len(h) == N_WORLDS and h.index.is_unique
        f, lo, hi = boot(h.skel_f1)
        r = dict(c=c, method=m, skel_f1=f, skel_f1_lo=lo, skel_f1_hi=hi, **{k: h[k].mean() for k in ("T_recall", "false_links", "C_linked", "O_linked", "T_missed")})
        r.update({f"camuv_minus_it_{k}": v for k, v in compare(x.skel_f1, h.skel_f1, ("above", "below")).items()})
        r.update({f"lenient_minus_it_{k}": v for k, v in compare(x.lenient_f1, h.skel_f1, ("above", "below")).items() if k in ("diff", "lo", "hi", "verdict")})
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    w = per_world()
    w.round(4).to_csv(OUT / "per_world.csv", index=False)
    rows, diff, mk = [], [], []
    W = {k: w.pivot(index="data_seed", columns="c", values=k) for k in ("skel_f1", "lenient_f1", "T_recall", "false_links")}
    for c, h in w.groupby("c"):
        h = h.set_index("data_seed")
        r = dict(c=c, method="CAM-UV", planned=len(h), finished=int((h.status == "finished").sum()))
        for k in SCORES:
            r[k], lo, hi = boot(h[k])
            if k in ("skel_f1", "lenient_f1", "T_recall", "false_links", "direction_share"):
                r[f"{k}_lo"], r[f"{k}_hi"] = lo, hi
        rows.append(dict(r, seconds_median=h.seconds.median(), seconds_max=h.seconds.max()))
        mk.append(dict(c=c, **h[COUNTS].mean()))
        diff.append(dict(rule="R2", c=c, what="F1: marks as no link minus marks as links", **compare(h.skel_f1, h.lenient_f1, ("marks help", "marks hurt"))))
    for a, b in ((10, 4), (18, 10)):
        for k, nm in (("skel_f1", "F1"), ("T_recall", "T-recall"), ("false_links", "false links")):
            diff.append(dict(rule="R1", c=f"{a}-{b}", what=nm, **compare(W[k][a], W[k][b], bounded=k != "false_links")))
    reg, diff, mk, ctx = pd.DataFrame(rows), pd.DataFrame(diff), pd.DataFrame(mk), context(w)
    for t, name in ((reg, "regime"), (diff, "differences"), (mk, "marks"), (ctx, "context")):
        t.round(4).to_csv(OUT / f"{name}.csv", index=False)
    pd.set_option("display.width", 230, "display.max_columns", 60, "display.max_rows", 200, "display.max_colwidth", 60)
    print(reg.T.round(3), diff.round(3), mk.T.round(2), ctx.T.round(3), sep="\n\n")
    print("same arrows in both runs:", w.same_arrows.sum(), "of", len(w), "| errors", len(list((ROOT / "errors").glob("*.txt"))))


if __name__ == "__main__":
    main()
