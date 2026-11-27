"""Extra RQ4 analyses on a sweep: incremental validity over world-only baselines, and the decision value
of a trust-or-fall-back rule (use the augmented graph only when the predicted P(gain > 0) > 0.5), all under
leave-one-family-out validation.

    python scripts/rq4/rq4_extra.py results/proxy/rq4_main docs/rq4/iter1 [results/proxy/rq4_ood]
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rq4"))
from rq4_analysis import SIGNALS, auroc, load  # noqa: E402

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import QuantileTransformer  # noqa: E402

BASE = ["n_samples", "n_observed", "g_edges_naive", "spec_excess_naive", "k"]


def logit():
    return make_pipeline(SimpleImputer(strategy="median"), QuantileTransformer(n_quantiles=200, output_distribution="normal"),
                         LogisticRegression(C=0.3, max_iter=2000))


def lofo_auroc(d, feats, group="mechanism"):
    p = np.full(len(d), np.nan)
    y = (d.gain_proj_f1 > 0).to_numpy()
    for g in d[group].unique():
        tr, te = (d[group] != g).to_numpy(), (d[group] == g).to_numpy()
        m = logit().fit(d.loc[tr, feats].to_numpy(float), y[tr])
        p[te] = m.predict_proba(d.loc[te, feats].to_numpy(float))[:, 1]
    return auroc(p, y), p


def main(run="results/proxy/rq4_main", out="docs/rq4/iter1", ood=None):
    out = ROOT / out
    df = load(ROOT / run)
    d = df[df.kind.isin(["pca", "ivae", "vae"]) & (df.variant == "ins") & (df.learner == "pc_always")].reset_index(drop=True)
    base_auc, _ = lofo_auroc(d, BASE)
    rows = []
    for s in SIGNALS:
        if s in d and SIGNALS[s][0] != "baseline" and d[s].notna().mean() > 0.5:
            a, _ = lofo_auroc(d, BASE + [s])
            rows.append(dict(signal=s, family=SIGNALS[s][0], auroc_base=base_auc, auroc_base_plus=a, delta=a - base_auc))
    inc = pd.DataFrame(rows).sort_values("delta", ascending=False)
    inc.to_csv(out / "incremental_validity.csv", index=False)
    print(inc.round(3).to_string())

    # decision value: per (world, proxy) choose augmented vs naive by the LOFO prediction
    feats = [s for s in SIGNALS if s in d and d[s].notna().mean() > 0.5]
    dec = []
    for name, fs in (("baseline only", BASE), ("all signals", feats), ("encoder gap + baseline", BASE + ["gap_edges", "gap_jacc", "gap_restored_frac", "leakfree"])):
        _, p = lofo_auroc(d, fs)
        use = p > 0.5
        f1 = np.where(use, d.proj_f1, d.proj_f1_base)
        dec.append(dict(rule=name, f1_policy=f1.mean(), f1_always_aug=d.proj_f1.mean(), f1_always_naive=d.proj_f1_base.mean(),
                        f1_oracle=np.maximum(d.proj_f1, d.proj_f1_base).mean(), frac_use=use.mean(),
                        precision_use=(d.gain_proj_f1[use] > 0).mean() if use.any() else np.nan))
    # per world: choose among {naive, in-sample, leave-pair-out} (iVAE k = argmax predicted, all k)
    dec = pd.DataFrame(dec)
    dec.to_csv(out / "decision_value.csv", index=False)
    print(dec.round(3).to_string())

    # three-way choice per (world, kind, k): naive vs ins vs lpo, using a LOFO classifier per variant
    v3 = df[df.kind.isin(["pca", "ivae"]) & df.variant.isin(["ins", "lpo"]) & (df.learner == "pc_always")].reset_index(drop=True)
    v3["is_lpo"] = (v3.variant == "lpo").astype(int)
    fs3 = [s for s in SIGNALS if s in v3 and v3[s].notna().mean() > 0.5] + ["is_lpo"]
    _, p3 = lofo_auroc(v3, fs3)
    v3["p"] = p3
    rows = []
    for (w, kd, k), g in v3.groupby(["dataset_id", "kind", "k"]):
        if len(g) < 2:
            continue
        base = g.proj_f1_base.iloc[0]
        best = g.loc[g.p.idxmax()]
        rows.append(dict(mechanism=g.mechanism.iloc[0], naive=base, ins=g[g.variant == "ins"].proj_f1.iloc[0],
                         lpo=g[g.variant == "lpo"].proj_f1.iloc[0], oracle=max(base, g.proj_f1.max()),
                         policy=best.proj_f1 if best.p > 0.5 else base, policy_lpo_or_naive=(
                             g[g.variant == "lpo"].proj_f1.iloc[0] if g[g.variant == "lpo"].p.iloc[0] > 0.5 else base)))
    three = pd.DataFrame(rows)
    t = three.groupby("mechanism").mean().T
    t["all"] = three.drop(columns="mechanism").mean()
    t.to_csv(out / "decision_three_way.csv")
    print(t.round(3))

    if ood:
        # train on the whole main sweep, test unchanged on the out-of-distribution sweep
        o = load(ROOT / ood)
        o = o[o.kind.isin(["pca", "ivae"]) & (o.variant == "ins") & (o.learner == "pc_always")].reset_index(drop=True)
        y, yo = (d.gain_proj_f1 > 0).to_numpy(), (o.gain_proj_f1 > 0).to_numpy()
        res = []
        for name, fs in (("baseline only", BASE), ("all signals", feats), ("encoder gap", ["gap_edges", "gap_jacc", "gap_restored_frac", "leakfree"]),
                         ("spectrum", ["spec_excess", "spec_top1", "spec_pr", "pspec_top1", "spec_drop", "spec_ratio", "top1_drop", "pr_drop"])):
            fs = [f for f in fs if f in o]
            for mname, mk in (("logit", logit), ("gbm", lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=40))):
                m = mk().fit(d[fs].to_numpy(float), y)
                p = m.predict_proba(o[fs].to_numpy(float))[:, 1]
                for grp, g in [("all", o.index)] + [(f"{c}={v}", o.index[o[c] == v]) for c in ("mechanism", "u_role") for v in sorted(o[c].unique())]:
                    if (yo[g]).any() and (~yo[g]).any():
                        res.append(dict(features=name, model=mname, subset=grp, n=len(g), frac_pos=yo[g].mean(),
                                        auroc=auroc(p[g], yo[g]), mean_p=p[g].mean()))
        res = pd.DataFrame(res)
        res.to_csv(out / "ood_transfer.csv", index=False)
        print(res.round(3).to_string())
        from rq4_analysis import validity
        sigs = [s for s in SIGNALS if s in o] + ["span_r2", "leak_edges", "mcc"]
        validity(o, sigs, n_boot=200).to_csv(out / "validity_ood_ins_pc_always.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
