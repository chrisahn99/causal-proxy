"""Analysis of results/proxy/rq4_select_uk (sub-question 4.5): can the signals choose u and k?"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rq4"))
from rq4_analysis import SIGNALS, auroc, load  # noqa: E402

INS_FEATS = ["spec_excess", "spec_top1", "spec_pr", "pspec_top1", "spec_drop", "spec_ratio", "top1_drop", "pr_drop",
             "eg_slope", "eg_slope_rel", "eg_slope_frac", "copy_r2_max", "copy_r2_mean", "g_frac_removed",
             "g_rm_tri_frac", "g_rm_fp_frac", "g_added", "fact_abs_corr", "fact_reject_rate", "ux_reject_rate",
             "ux_drop", "heldout_neg_elbo", "stab_cca", "stab_jacc", "n_samples", "n_observed", "g_edges_naive",
             "spec_excess_naive", "k"]


def main(run="results/proxy/rq4_select_uk", main_run="results/proxy/rq4_main", out="docs/rq4/iter1"):
    out = ROOT / out
    df = load(ROOT / run)
    df["u_variant"] = df.u_variant.astype(str).replace({"True": "true"})
    df["cand"] = np.where(df.kind == "vae", "vae", "ivae_u" + df.u_variant.astype(str)) + "_k" + df.k.astype(str)
    c = df[(df.kind != "none") & (df.variant == "ins") & (df.learner == "pc_always")].copy()
    c["u_cand"] = np.where(c.kind == "vae", "none (VAE)", c.u_variant)

    # model trained on the main sweep (in-sample signals only), applied unchanged here: a transfer test
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = load(ROOT / main_run)
    m = m[m.kind.isin(["pca", "ivae", "vae"]) & (m.variant == "ins") & (m.learner == "pc_always")]
    feats = [f for f in INS_FEATS if f in m and f in c]
    reg = HistGradientBoostingRegressor(max_depth=3, max_iter=300, learning_rate=0.05, min_samples_leaf=40)
    reg.fit(m[feats].to_numpy(float), m.gain_proj_f1.to_numpy())
    c["pred_gain"] = reg.predict(c[feats].to_numpy(float))

    # (a) what u and k do to the graph
    by_u = c.groupby(["mechanism", "u_cand"]).agg(f1=("proj_f1", "mean"), gain=("gain_proj_f1", "mean"),
                                                 frac_pos=("gain_pos", "mean"), span_r2=("span_r2", "mean"),
                                                 mcc=("mcc", "mean"), ux=("ux_reject_rate", "mean"),
                                                 fact=("fact_reject_rate", "mean"), elbo=("heldout_neg_elbo", "mean")).reset_index()
    by_u.to_csv(out / "select_by_u.csv", index=False)
    by_k = c.assign(k_rel=c.k - c.q).groupby(["mechanism", "k_rel"]).agg(
        f1=("proj_f1", "mean"), gain=("gain_proj_f1", "mean"), span_r2=("span_r2", "mean"), n=("k", "size")).reset_index()
    by_k.to_csv(out / "select_by_k.csv", index=False)

    # (b) per-world choice by each rule
    rules = {s: SIGNALS[s][1] for s in SIGNALS if s in c and SIGNALS[s][1] != 0}
    rows = []
    for w, g in c.groupby("dataset_id"):
        base = g.proj_f1_base.iloc[0]
        r = dict(dataset_id=w, mechanism=g.mechanism.iloc[0], q=g.q.iloc[0], naive=base,
                 best=g.proj_f1.max(), best_or_naive=max(g.proj_f1.max(), base), random=g.proj_f1.mean(),
                 true_u_k_q=g[(g.u_cand == "true") & (g.k == g.q)].proj_f1.mean(),
                 true_u_elbo=g[g.u_cand == "true"].sort_values("heldout_neg_elbo").proj_f1.iloc[0],
                 oracle_span=g.sort_values("span_r2").proj_f1.iloc[-1],
                 model=g.loc[g.pred_gain.idxmax()].proj_f1,
                 model_or_naive=g.loc[g.pred_gain.idxmax()].proj_f1 if g.pred_gain.max() > 0 else base)
        for s, sign in rules.items():
            gg = g.dropna(subset=[s])
            if len(gg):
                r[f"by_{s}"] = gg.loc[(sign * gg[s]).idxmax()].proj_f1
        rows.append(r)
    sel = pd.DataFrame(rows)
    sel.to_csv(out / "select_per_world.csv", index=False)
    cols = [x for x in sel.columns if x not in ("dataset_id", "mechanism", "q")]
    summ = pd.DataFrame({"mean_f1": sel[cols].mean(), "se": sel[cols].sem(),
                         "regret_vs_best": (sel["best"].to_numpy()[:, None] - sel[cols]).mean(),
                         "win_vs_naive": (sel[cols].sub(sel.naive, axis=0) > 0).mean()}).sort_values("mean_f1", ascending=False)
    summ.to_csv(out / "select_summary.csv")
    summ_f = sel.groupby("mechanism")[cols].mean().T
    summ_f.to_csv(out / "select_summary_by_family.csv")

    # (c) can the signals tell a valid u from an invalid one? (within world, k fixed: AUROC averaged)
    iv = c[c.kind == "ivae"].copy()
    iv["valid_u"] = iv.u_variant.isin(["true", "coarse2"])
    uv = []
    for s in [x for x in SIGNALS if x in iv] + ["span_r2", "mcc", "pred_gain"]:
        a = [auroc(g[s].to_numpy(float), g.valid_u.to_numpy()) for _, g in iv.groupby(["dataset_id", "k"])
             if g[s].notna().all() and g[s].std() > 0]
        if a:
            uv.append(dict(signal=s, family=SIGNALS.get(s, ("truth/model", 0))[0], mean_auroc=np.nanmean(a), n=len(a)))
    pd.DataFrame(uv).sort_values("mean_auroc").to_csv(out / "select_u_validity.csv", index=False)

    # (d) within-world rank correlation of each signal with F1 across the 25 candidates
    ww = []
    for s in [x for x in SIGNALS if x in c] + ["span_r2", "mcc", "pred_gain"]:
        v = [spearmanr(g[s], g.proj_f1)[0] for _, g in c.groupby("dataset_id") if g[s].notna().sum() > 5 and g[s].std() > 0]
        if v:
            ww.append(dict(signal=s, family=SIGNALS.get(s, ("truth/model", 0))[0], mean_rho=np.nanmean(v),
                           se=np.nanstd(v) / np.sqrt(len(v)), n=len(v)))
    pd.DataFrame(ww).sort_values("mean_rho").to_csv(out / "select_within_world.csv", index=False)
    print(summ.round(3).to_string())
    print(by_u.round(3).to_string())
    print(pd.DataFrame(uv).sort_values("mean_auroc").round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
