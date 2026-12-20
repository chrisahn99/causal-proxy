#!/usr/bin/env python
"""Analysis of the RQ2 tests (T0-T7). Prints the tables and writes them to results/proxy/rq2_analysis/.

    python scripts/rq2_analysis.py            # every test whose results exist
    python scripts/rq2_analysis.py t1 t7      # selected tests

T0  starter config: encoders x pervasiveness           (results/proxy/rq2_leave_pair_out)
T1  learned proxies vs noisy oracles at matched R^2    (+ rq2_t1_matched_r2)
T2  lpo trade-off: number of blocks K x N              (rq2_t2_tradeoff)
T3  pervasiveness threshold (+ iVAE)                   (rq2_t3_pervasiveness, rq2_t3b_pervasiveness_ivae)
T4  leave-neighbourhood-out                            (rq2_t4_neighbourhood)
T5  population partial correlations                    (rq2_t5_population/summary.csv)
T6  benchmarks B01 / G01                               (rq2_t6_benchmarks/runs.csv)
T7  orientations and footprints                        (from T0)
T6G T6 with the non-linear GCM test                    (rq2_t6_benchmarks_gcm/runs.csv)
GCM T0 / T1 with GCM on the MLP worlds                 (rq2_t0_gcm, rq2_t1_gcm)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from cei_ivae.proxy import analysis as A
from cei_ivae.proxy.sweep import expand_jobs, load_config

R = Path("results/proxy")
OUT = R / "rq2_analysis"
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 400)

GRAPH = ["proj_f1", "proj_recall", "proj_fn", "spurious_confounded", "spurious_other",
         "frac_confounded_pairs_linked"]
PROXY = ["span_r2", "leak_edges"]


def show(title, df, name=None, digits=3):
    text = f"\n=== {title} ===\n{df.round(digits).to_string()}\n"
    print(text)
    if name:
        OUT.mkdir(parents=True, exist_ok=True)
        df.to_csv(OUT / f"{name}.csv")
        with open(OUT / "tables.txt", "a", encoding="utf-8") as f:
            f.write(text)


def runs(name):
    p = R / name / "runs.csv"
    return A.load_runs(R / name) if p.exists() else None


def with_blocks(df, name):
    """Add the lpo_blocks K (not in runs.csv) from the expanded config."""
    cfg = load_config(R / name / "config.yaml")
    jb = {j["job_id"]: j["proxy"]["blocks"] for j in expand_jobs(cfg)}
    df = df.copy()
    df["blocks"] = df.job_id.map(jb)
    df["variant"] = np.where(df.encoder == "lpo_blocks", "lpo_K" + df.blocks.astype("Int64").astype(str),
                             df.encoder)
    return df


def paired(df, by, a, b, metric, key=("dataset_id",)):
    """Mean of metric[b] - metric[a] over matched rows, and share of positive differences."""
    w = df.pivot_table(index=list(key) + list(by), columns="encoder", values=metric)
    if a not in w or b not in w:
        return None
    d = (w[b] - w[a]).dropna()
    return d


# ----------------------------------------------------------------------------------------------------
def t0():
    df = runs("rq2_leave_pair_out")
    pa = df[df.learner == "pc_always"]
    show("T0 pc_always: kind x encoder", pa.groupby(["kind", "encoder"])[GRAPH + PROXY].mean(), "t0_summary")


def t1():
    t0r, t1r = runs("rq2_leave_pair_out"), runs("rq2_t1_matched_r2")
    if t1r is None:
        return print("T1: no results yet")
    learn = t0r[(t0r.learner == "pc_always") & t0r.kind.isin(["xproj", "pca", "ivae"])]
    noisy = t1r[(t1r.learner == "pc_always") & (t1r.kind == "noisy_oracle")]
    curve = noisy.groupby(["dataset_id", "r2_target"])[GRAPH + ["span_r2"]].mean().reset_index()
    out = []
    for _, r in learn.iterrows():
        c = curve[curve.dataset_id == r.dataset_id].sort_values("span_r2")
        if len(c) < 3 or np.isnan(r.span_r2):
            continue
        rec = dict(dataset_id=r.dataset_id, kind=r.kind, encoder=r.encoder, hidden_children=r.hidden_children,
                   n_observed=r.n_observed, mechanism=r.mechanism, span_r2=r.span_r2, leak_edges=r.leak_edges)
        for m in GRAPH:
            ref = float(np.interp(r.span_r2, c.span_r2, c[m]))
            rec[f"{m}"] = r[m]
            rec[f"{m}_noisy"] = ref
            rec[f"gap_{m}"] = r[m] - ref          # > 0 for fn / spurious = worse than a leak-free proxy
        out.append(rec)
    g = pd.DataFrame(out)
    g.to_csv(OUT / "t1_matched_rows.csv", index=False)
    cols = ["span_r2", "leak_edges"] + [f"{m}{s}" for m in ("proj_f1", "proj_fn", "spurious_other",
                                                             "frac_confounded_pairs_linked") for s in ("", "_noisy")]
    show("T1 learned proxy vs noisy oracle at the same span_r2 (pc_always, mean over worlds)",
         g.groupby(["kind", "encoder"])[cols].mean(), "t1_matched")
    show("T1 gap to the leak-free reference (proxy - noisy oracle), by children",
         g.pivot_table(index=["kind", "encoder"], columns="hidden_children",
                       values=["gap_proj_f1", "gap_proj_fn", "gap_spurious_other"]), "t1_gap_by_children")
    lines = []
    for (k, e), s in g.groupby(["kind", "encoder"]):
        rho = spearmanr(s.leak_edges, s.gap_proj_f1).correlation
        lines.append(dict(kind=k, encoder=e, n=len(s), spearman_leak_vs_gapF1=rho,
                          share_gapF1_within_0p05=float((s.gap_proj_f1.abs() <= 0.05).mean())))
    show("T1 does leakage explain the gap?", pd.DataFrame(lines).set_index(["kind", "encoder"]), "t1_leak_vs_gap")
    # pure M1 curve: noisy oracle F1 / confounded linked against R^2
    show("T1 noisy-oracle curve (M1 only): metric vs target R^2",
         noisy.groupby("r2_target")[GRAPH + ["span_r2"]].mean(), "t1_noisy_curve")
    na = t1r[(t1r.learner == "pc_always") & (t1r.kind == "none")][GRAPH].mean()
    print("naive PC (same worlds):", na.round(3).to_dict())


def t2():
    df = runs("rq2_t2_tradeoff")
    if df is None:
        return print("T2: no results yet")
    df = with_blocks(df, "rq2_t2_tradeoff")
    df = A.add_gain(df, ["proj_f1"])
    lab = df.kind + "|" + df.variant.where(df.kind.isin(["xproj", "pca"]), "") + \
        df.r2_target.map(lambda v: "" if np.isnan(v) else f"r2={v}")
    df["label"] = lab
    for m in ["proj_f1", "gain_proj_f1", "proj_fn", "spurious_confounded", "span_r2", "leak_edges"]:
        show(f"T2 {m}: proxy x N (mean over children, mechanisms, seeds)",
             df.pivot_table(index="label", columns="n_samples", values=m), f"t2_{m}")
    show("T2 F1 by children x N", df.pivot_table(index="label", columns=["hidden_children", "n_samples"],
                                                 values="proj_f1"), "t2_f1_children_N")
    best = df[df.kind.isin(["xproj", "pca"])].groupby(["kind", "hidden_children", "n_samples", "variant"]) \
        .proj_f1.mean().reset_index()
    best = best.loc[best.groupby(["kind", "hidden_children", "n_samples"]).proj_f1.idxmax()]
    show("T2 best encoder variant per regime", best.set_index(["kind", "hidden_children", "n_samples"]), "t2_best")


def t3():
    df = runs("rq2_t3_pervasiveness")
    if df is None:
        return print("T3: no results yet")
    df = A.add_gain(df, ["proj_f1"])
    df["label"] = df.kind + "|" + df.encoder + df.r2_target.map(lambda v: "" if np.isnan(v) else f"|r2={v}")
    for m in ["proj_f1", "gain_proj_f1", "frac_confounded_pairs_linked", "proj_fn", "span_r2", "leak_edges"]:
        show(f"T3 {m} vs children (q=1 | q=3)",
             df.pivot_table(index="label", columns=["n_hidden", "hidden_children"], values=m), f"t3_{m}")
    # where does lpo come within 0.05 F1 of the oracle, and where does it beat naive?
    w = df.pivot_table(index=["n_hidden", "hidden_children", "mechanism"], columns="label", values="proj_f1")
    thr = pd.DataFrame({
        "oracle": w["oracle|insample"], "naive": w["none|insample"],
        "xproj_lpo": w["xproj|lpo_exact"], "pca_lpo": w["pca|lpo_exact"]})
    thr["xproj_lpo_gap_to_oracle"] = thr.oracle - thr.xproj_lpo
    thr["xproj_lpo_gain_vs_naive"] = thr.xproj_lpo - thr.naive
    thr["pca_lpo_gain_vs_naive"] = thr.pca_lpo - thr.naive
    show("T3 thresholds", thr, "t3_thresholds")
    iv = runs("rq2_t3b_pervasiveness_ivae")
    if iv is not None:
        iv = A.add_gain(iv, ["proj_f1"])
        show("T3b iVAE along children (linear, q=3)",
             iv.pivot_table(index=["kind", "encoder"], columns="hidden_children",
                            values=["proj_f1", "gain_proj_f1", "span_r2", "leak_edges"]), "t3b_ivae")


def t4():
    df = runs("rq2_t4_neighbourhood")
    if df is None:
        return print("T4: no results yet")
    df = A.add_gain(df, ["proj_f1"])
    cols = GRAPH + PROXY + ["gain_proj_f1"] + [c for c in ("lno_fallback", "lno_mean_neighbours") if c in df]
    show("T4 kind x encoder", df.groupby(["kind", "encoder"])[cols].mean(), "t4_summary")
    show("T4 F1 by degree x children", df.pivot_table(index=["kind", "encoder"],
                                                      columns=["expected_degree", "hidden_children"],
                                                      values="proj_f1"), "t4_f1_degree_children")
    show("T4 leakage by degree", df.pivot_table(index=["kind", "encoder"], columns="expected_degree",
                                                values="leak_edges"), "t4_leak_degree")
    lines = []
    for kind in ("xproj", "pca"):
        sub = df[df.kind == kind]
        for enc in ("lno_true", "lno_est"):
            for m in ("proj_f1", "proj_fn", "spurious_confounded"):
                d = paired(sub, (), "lpo_exact", enc, m)
                if d is None or not len(d):
                    continue
                p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
                lines.append(dict(kind=kind, encoder=enc, metric=m, mean_diff_vs_lpo=d.mean(),
                                  share_positive=float((d > 0).mean()), wilcoxon_p=p, n=len(d)))
    show("T4 paired vs lpo_exact (same world)", pd.DataFrame(lines).set_index(["kind", "encoder", "metric"]),
         "t4_paired")


def t5():
    p = R / "rq2_t5_population" / "summary.csv"
    if not p.exists():
        return print("T5: no results yet")
    s = pd.read_csv(p)
    for m in ["span_r2", "leak_delta", "rho_conf_median", "rho_other_median", "edge_attenuation_median",
              "spur_conf_N1000", "spur_conf_N5000", "spur_conf_N20000", "spur_other_N5000", "missed_N5000"]:
        show(f"T5 {m}: proxy x (d, children)", s.pivot_table(index="proxy", columns=["d", "c"], values=m),
             f"t5_{m}")


def t6(run="rq2_t6_benchmarks", tag="t6"):
    p = R / run / "runs.csv"
    if not p.exists():
        return print(f"{tag.upper()}: no results yet")
    df = pd.read_csv(p)
    df["k_hidden"] = df["mask"]
    T = tag.upper()
    show(f"{T} mean per benchmark x proxy", df.groupby(["benchmark", "proxy"])[GRAPH + PROXY + ["r2_h_given_x"]]
         .mean(), f"{tag}_summary")
    show(f"{T} by mask", df.pivot_table(index="proxy", columns=["benchmark", "mask"], values="proj_f1"),
         f"{tag}_f1_mask")
    lines = []
    for bench, sub in df.groupby("benchmark"):
        w = sub.pivot_table(index="dataset", columns="proxy", values="proj_f1")
        naive = w["none"]
        for col in w.columns:
            if col == "none":
                continue
            d = (w[col] - naive).dropna()
            lines.append(dict(benchmark=bench, proxy=col, dF1_vs_naive=d.mean(), wins=float((d > 0).mean()),
                              losses=float((d < 0).mean()), n=len(d)))
        for kind in ("xproj", "pca"):
            a, b = f"{kind}|k=q|insample", f"{kind}|k=q|lpo_exact"
            d = (w[b] - w[a]).dropna()
            lines.append(dict(benchmark=bench, proxy=f"{kind}: lpo_exact - insample", dF1_vs_naive=d.mean(),
                              wins=float((d > 0).mean()), losses=float((d < 0).mean()), n=len(d)))
    show(f"{T} paired differences (F1)", pd.DataFrame(lines).set_index(["benchmark", "proxy"]), f"{tag}_paired")


def t6g():
    """T6 with the non-linear GCM test, and the change from Fisher-z on the same datasets."""
    t6("rq2_t6_benchmarks_gcm", "t6g")
    pf, pg = R / "rq2_t6_benchmarks" / "runs.csv", R / "rq2_t6_benchmarks_gcm" / "runs.csv"
    if not (pf.exists() and pg.exists()):
        return
    both = pd.concat([pd.read_csv(pf).assign(ci_test="fisherz"), pd.read_csv(pg)], ignore_index=True)
    show("T6g Fisher-z vs GCM, mean per benchmark x proxy",
         both.pivot_table(index="proxy", columns=["benchmark", "ci_test"],
                          values=["proj_f1", "frac_confounded_pairs_linked"]), "t6g_vs_fisherz")


def gcm():
    """T0 and T1 with the non-linear GCM test (MLP worlds), against Fisher-z on the same worlds."""
    g0, g1, f0, f1 = runs("rq2_t0_gcm"), runs("rq2_t1_gcm"), runs("rq2_leave_pair_out"), runs("rq2_t1_matched_r2")
    if g0 is None:
        return print("GCM: no results yet")
    f0 = f0[(f0.learner == "pc_always") & (f0.mechanism == "mlp") & f0.dataset_id.isin(g0.dataset_id)]
    both = pd.concat([f0.assign(ci_test="fisherz"), g0], ignore_index=True)
    show("T0-GCM: Fisher-z vs GCM on the MLP worlds of T0 (same datasets)",
         both.pivot_table(index=["kind", "encoder"], columns="ci_test", values=GRAPH + PROXY), "gcm_t0_vs_fisherz")
    base = g0[g0.kind == "none"].set_index("dataset_id").proj_f1
    g = g0[g0.kind != "none"].copy()
    g["gain"] = g.proj_f1.values - base.reindex(g.dataset_id).values
    show("T0-GCM gain over naive PC (GCM) by children", g.pivot_table(index=["kind", "encoder"],
                                                                     columns="hidden_children", values="gain"),
         "gcm_t0_gain_children")
    lines = []
    for (k, e), s in g.groupby(["kind", "encoder"]):
        lines.append(dict(kind=k, encoder=e, gain=s.gain.mean(), wins=float((s.gain > 0).mean()),
                          losses=float((s.gain < 0).mean()), n=len(s)))
    show("T0-GCM paired with naive PC (GCM)", pd.DataFrame(lines).set_index(["kind", "encoder"]), "gcm_t0_paired")
    if g1 is None:
        return
    noisy = g1[g1.kind == "noisy_oracle"]
    curve = noisy.groupby("r2_target")[GRAPH + ["span_r2"]].mean()
    show("T1-GCM leak-free curve (MLP worlds)", curve, "gcm_t1_curve")
    fz = f1[(f1.learner == "pc_always") & (f1.kind == "noisy_oracle") & (f1.mechanism == "mlp")
            & f1.r2_target.isin(noisy.r2_target.unique())].groupby("r2_target").proj_f1.mean()
    show("T1 leak-free F1 on the MLP worlds: Fisher-z vs GCM",
         pd.DataFrame({"fisherz": fz, "gcm": curve.proj_f1}), "gcm_t1_vs_fisherz")
    c = noisy.groupby(["dataset_id", "r2_target"])[GRAPH + ["span_r2"]].mean().reset_index()
    out = []
    for _, r in g0[g0.kind.isin(["xproj", "pca", "ivae"])].iterrows():
        cc = c[c.dataset_id == r.dataset_id].sort_values("span_r2")
        if len(cc) < 3 or np.isnan(r.span_r2):
            continue
        ref = float(np.interp(r.span_r2, cc.span_r2, cc.proj_f1))
        out.append(dict(kind=r.kind, encoder=r.encoder, span_r2=r.span_r2, proj_f1=r.proj_f1, proj_f1_noisy=ref,
                        gap=r.proj_f1 - ref))
    show("T1-GCM learned proxy vs leak-free proxy at the same span R^2 (MLP worlds)",
         pd.DataFrame(out).groupby(["kind", "encoder"]).mean(), "gcm_t1_matched")


def t7():
    df = runs("rq2_leave_pair_out")
    cols = ["proj_orient_acc", "proj_orient_correct", "proj_orient_reversed", "proj_orient_undirected",
            "fp_precision", "fp_recall", "fp_f1"]
    cols = [c for c in cols if c in df]
    show("T7 orientations and footprints (T0 runs)", df.groupby(["learner", "kind", "encoder"])[cols].mean(),
         "t7_orient_footprints")
    show("T7 orientation accuracy by children", df.pivot_table(index=["learner", "kind", "encoder"],
                                                               columns="hidden_children",
                                                               values="proj_orient_acc"), "t7_orient_children")


TESTS = dict(t0=t0, t1=t1, t2=t2, t3=t3, t4=t4, t5=t5, t6=t6, t7=t7, t6g=t6g, gcm=gcm)

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    which = [a.lower() for a in sys.argv[1:]] or list(TESTS)
    if not sys.argv[1:]:
        (OUT / "tables.txt").write_text("", encoding="utf-8")
    for t in which:
        TESTS[t]()
