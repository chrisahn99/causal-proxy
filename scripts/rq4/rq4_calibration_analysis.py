"""Analysis of ``results/proxy/rq4_calibration`` (sub-question 4.2): calibration of the residual spectrum."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rq4"))
from rq4_analysis import auroc  # noqa: E402

STATS = ["spec_n_spikes", "spec_excess", "spec_top1", "spec_perm_z", "spec_perm_excess", "spec_pr", "pspec_top1",
         "pspec_rank1", "gn_top1_z", "gn_excess", "gn_n_spikes", "gg_top1_z", "gg_excess", "gg_n_spikes", "true_gn_top1_z", "true_gn_excess"]
RULES = {"MP edge (spec_n_spikes>0)": lambda d: d.spec_n_spikes > 0,
         "permutation null (top1 > q95)": lambda d: d.spec_perm_excess > 0,
         "graph-aware null (top1 > q95)": lambda d: d.gn_excess > 0,
         "graph-aware null, z > 3": lambda d: d.gn_top1_z > 3,
         "GGM 2-hop null (top1 > q95)": lambda d: d.gg_excess > 0,
         "true-DAG null (top1 > q95)": lambda d: d.true_gn_excess > 0}


def main(run="results/proxy/rq4_calibration", out="docs/rq4/iter1"):
    df = pd.read_csv(ROOT / run / "runs.csv")
    out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    df["wid"] = df[["n_observed", "expected_degree", "graph", "n_samples", "data_seed", "n_hidden", "mechanism"]].astype(str).agg("_".join, axis=1)

    # (a) false positives: no residual confounding (null worlds, and oracle-conditioned confounded worlds)
    nul = df[(df.n_left == 0)].copy()
    nul["world"] = np.where(nul.n_hidden == 0, "q=0 (naive X)", "oracle k>=q")
    fpr = []
    for (w, deg), g in nul.groupby(["world", "expected_degree"]):
        fpr.append(dict(world=w, expected_degree=deg, n=len(g), **{r: f(g).mean() for r, f in RULES.items()},
                        spec_pr=g.spec_pr.mean(), mp_spikes_mean=g.spec_n_spikes.mean()))
    pd.DataFrame(fpr).to_csv(out / "calib_false_positive.csv", index=False)
    fpr_d = nul.groupby(["world", "n_observed", "n_samples"]).apply(
        lambda g: pd.Series({r: f(g).mean() for r, f in RULES.items()})).reset_index()
    fpr_d.to_csv(out / "calib_false_positive_by_d_n.csv", index=False)

    # (b) detection of a missing confounder (k too small): n_left > 0 vs n_left = 0
    lab = df[df.n_left.notna()]
    det = []
    for s in STATS:
        a_all = auroc(lab[s].to_numpy(float), (lab.n_left > 0).to_numpy())
        conf = lab[lab.n_hidden > 0]
        a_conf = auroc(conf[s].to_numpy(float), (conf.n_left > 0).to_numpy())
        # within world: is the statistic larger with one confounder left than with none left?
        ww = []
        for _, g in conf.groupby("wid"):
            a = g[g.proxy == "oracle_k=q-1"][s]
            b = g[g.proxy == "oracle_k=q"][s]
            c = g[g.proxy == "none"][s]
            if len(a) and len(b):
                ww.append(float(a.iloc[0] > b.iloc[0]))
        wn = [float(g[g.proxy == "none"][s].iloc[0] > g[g.proxy == "oracle_k=q"][s].iloc[0])
              for _, g in conf.groupby("wid") if len(g[g.proxy == "oracle_k=q"])]
        det.append(dict(stat=s, auroc_all_worlds=a_all, auroc_confounded_worlds=a_conf,
                        within_world_qm1_gt_q=np.mean(ww) if ww else np.nan, within_world_none_gt_q=np.mean(wn)))
    pd.DataFrame(det).to_csv(out / "calib_detection.csv", index=False)

    # (c) does the statistic track the damage? noisy oracles / pca: Spearman with spurious confounded edges
    conf = df[df.n_hidden > 0]
    trk = []
    for s in STATS:
        r_pool = spearmanr(conf[s], conf.spurious_confounded, nan_policy="omit")[0]
        ws = [spearmanr(g[s], g.spurious_confounded)[0] for _, g in conf.groupby("wid")
              if g[s].std() > 0 and g.spurious_confounded.std() > 0]
        trk.append(dict(stat=s, spearman_pooled=r_pool, within_world_mean=np.nanmean(ws), n_worlds=len(ws),
                        r_span=spearmanr(conf[s], conf.span_r2, nan_policy="omit")[0]))
    pd.DataFrame(trk).to_csv(out / "calib_tracking.csv", index=False)

    # (d) spike counting
    cnt = lab[lab.n_hidden > 0].groupby("n_left")[["spec_n_spikes", "gn_n_spikes", "gg_n_spikes"]].agg(["mean", "std"])
    cnt.to_csv(out / "calib_spike_count.csv")
    print(pd.DataFrame(fpr).round(2).to_string())
    print(pd.DataFrame(det).round(2).to_string())
    print(pd.DataFrame(trk).round(2).to_string())
    print(cnt.round(2))


if __name__ == "__main__":
    main(*sys.argv[1:])
