"""
Analysis of the RQ4 main sweep (``results/proxy/rq4_main``): predictive validity of ground-truth-free
signals for the gain over naive PC, in-family and across families (4.1, 4.3), combinations under
leave-one-family-out validation (4.4), and proxy selection (4.5).

    python scripts/rq4/rq4_analysis.py --run results/proxy/rq4_main --out docs/rq4/iter1
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

GAIN_METRICS = ["proj_f1", "proj_fp", "proj_fn", "spurious_confounded", "proj_recall", "proj_precision"]
NAIVE_SIGNALS = ["spec_excess", "spec_top1", "spec_pr", "spec_perm_z", "pspec_top1", "ux_reject_rate", "eg_slope",
                 "eg_edges_100", "g_edges"]

# (signal, family, expected sign of the association with the gain) -- written down before looking
SIGNALS = {
    # residual-confounding spectrum
    "spec_excess": ("spectrum", -1), "spec_top1": ("spectrum", -1), "spec_n_spikes": ("spectrum", -1),
    "spec_perm_z": ("spectrum", -1), "spec_pr": ("spectrum", -1), "pspec_top1": ("spectrum", -1),
    "spec_drop": ("spectrum", +1), "spec_ratio": ("spectrum", -1), "top1_drop": ("spectrum", +1),
    "pr_drop": ("spectrum", +1),
    # edge growth with N
    "eg_slope": ("edge growth", -1), "eg_slope_rel": ("edge growth", -1), "eg_slope_frac": ("edge growth", -1),
    # leakage / encoder gap
    "gap_jacc": ("encoder gap", -1), "gap_edges": ("encoder gap", -1), "gap_restored_frac": ("encoder gap", -1),
    "leakfree": ("encoder gap", -1),
    # copy latents
    "copy_r2_max": ("copy", -1), "copy_r2_mean": ("copy", -1),
    # graph change vs naive
    "g_frac_removed": ("graph change", -1), "g_rm_tri_frac": ("graph change", +1), "g_rm_fp_frac": ("graph change", +1),
    "g_added": ("graph change", -1),
    # u-based
    "fact_abs_corr": ("factorization", -1), "fact_reject_rate": ("factorization", -1),
    "ux_reject_rate": ("u-X", -1), "ux_drop": ("u-X", +1),
    # representation quality
    "heldout_neg_elbo": ("ELBO", -1), "stab_cca": ("seed stability", +1), "stab_jacc": ("seed stability", -1),
    # observable baselines (world descriptors, no proxy information)
    "n_samples": ("baseline", 0), "n_observed": ("baseline", 0), "g_edges_naive": ("baseline", 0),
    "spec_excess_naive": ("baseline", 0), "k": ("baseline", 0),
}
TRUTH = {"span_r2": +1, "mcc": +1, "leak_edges": -1}       # reference only: these use H


# ----------------------------------------------------------------------------
def load(run: Path) -> pd.DataFrame:
    df = pd.read_csv(run / "runs.csv", low_memory=False)
    naive = df[df.kind == "none"].drop_duplicates(["dataset_id", "learner"])
    base = naive[["dataset_id", "learner"] + GAIN_METRICS].rename(columns={m: f"{m}_base" for m in GAIN_METRICS})
    df = df.merge(base, on=["dataset_id", "learner"], how="left")
    for m in GAIN_METRICS:
        df[f"gain_{m}"] = df[m] - df[f"{m}_base"]
    nv = naive[naive.learner == "pc_always"][["dataset_id"] + [c for c in NAIVE_SIGNALS if c in naive]]
    nv = nv.rename(columns={c: f"{c}_nv" for c in NAIVE_SIGNALS})
    df = df.merge(nv, on="dataset_id", how="left")
    df["spec_drop"] = df["spec_excess_naive"] - df["spec_excess"]
    df["spec_ratio"] = df["spec_excess"] / df["spec_excess_naive"].clip(lower=1e-6)
    df["top1_drop"] = df["spec_top1_naive"] - df["spec_top1"]
    df["pr_drop"] = df["spec_pr_nv"] - df["spec_pr"]
    df["ux_drop"] = df["ux_reject_rate_nv"] - df["ux_reject_rate"]
    df["eg_slope_rel"] = df["eg_slope"] - df["eg_slope_nv"]
    df["eg_slope_frac"] = df["eg_slope"] / df["eg_edges_100"].clip(lower=1)
    df["gain_pos"] = df["gain_proj_f1"] > 0
    df["d_bucket"] = np.where(df.n_observed <= 15, "d<=15", "d>=20")
    df["n_bucket"] = np.where(df.n_samples <= 2000, "N<=2000", "N>=5000")
    df["pervasive"] = np.where(df.hidden_children / df.n_observed >= 0.4, "c/d>=0.4", "c/d<0.4")
    return df


def auroc(s: np.ndarray, y: np.ndarray) -> float:
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def validity(d: pd.DataFrame, signals, target="gain_proj_f1", n_boot=300, seed=0) -> pd.DataFrame:
    """Spearman with the gain and AUROC for gain > 0, with 95% cluster-bootstrap CIs (clusters: worlds)."""
    rng = np.random.default_rng(seed)
    worlds = d.dataset_id.unique()
    idx = {w: np.flatnonzero(d.dataset_id.to_numpy() == w) for w in worlds}
    boots = [np.concatenate([idx[w] for w in rng.choice(worlds, len(worlds))]) for _ in range(n_boot)]
    rows = []
    for s in signals:
        if s not in d:
            continue
        x, y = d[s].to_numpy(float), d[target].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 10 or np.nanstd(x[ok]) == 0:
            continue
        rho = spearmanr(x[ok], y[ok])[0]
        a = auroc(x[ok], y[ok] > 0)
        br, ba = [], []
        for b in boots:
            bb = b[ok[b]]
            if len(bb) < 10:
                continue
            br.append(spearmanr(x[bb], y[bb])[0])
            ba.append(auroc(x[bb], y[bb] > 0))
        fam, sign = SIGNALS.get(s, ("truth", TRUTH.get(s, 0)))
        rows.append(dict(signal=s, family=fam, expected=sign, n=int(ok.sum()), n_worlds=d.dataset_id[ok].nunique(),
                         spearman=rho, rho_lo=np.nanpercentile(br, 2.5), rho_hi=np.nanpercentile(br, 97.5),
                         auroc=a, auroc_lo=np.nanpercentile(ba, 2.5), auroc_hi=np.nanpercentile(ba, 97.5),
                         frac_pos=float((y[ok] > 0).mean())))
    return pd.DataFrame(rows)


def within_world(d: pd.DataFrame, signals, target="gain_proj_f1", min_n=4) -> pd.DataFrame:
    """Mean over worlds of the Spearman correlation across the proxies of one world (selection-relevant)."""
    rows = []
    for s in signals:
        if s not in d:
            continue
        vals = []
        for _, g in d.groupby("dataset_id"):
            g = g[[s, target]].dropna()
            if len(g) >= min_n and g[s].std() > 0 and g[target].std() > 0:
                vals.append(spearmanr(g[s], g[target])[0])
        if vals:
            v = np.asarray(vals); v = v[np.isfinite(v)]
            rows.append(dict(signal=s, family=SIGNALS.get(s, ("truth", 0))[0], n_worlds=len(v), mean_rho=v.mean(),
                             se=v.std(ddof=1) / np.sqrt(len(v)), frac_pos=(v > 0).mean()))
    return pd.DataFrame(rows)


def transfer(d: pd.DataFrame, signals, group="mechanism", target="gain_proj_f1") -> pd.DataFrame:
    """For every (train family -> test family): sign and threshold of each signal chosen on the train family
    (best balanced accuracy for gain > 0), applied unchanged to the test family."""
    rows = []
    fams = sorted(d[group].dropna().unique())
    for s in signals:
        if s not in d:
            continue
        for tr in fams:
            a = d[d[group] == tr][[s, target]].dropna()
            if len(a) < 20 or a[s].std() == 0:
                continue
            ya = a[target].to_numpy() > 0
            if ya.all() or (~ya).all():
                continue
            best = (-1, None, None)
            for sign in (1, -1):
                sc = sign * a[s].to_numpy()
                for t in np.unique(np.quantile(sc, np.linspace(0.02, 0.98, 49))):
                    pred = sc > t
                    ba = 0.5 * (pred[ya].mean() + (~pred[~ya]).mean())
                    if ba > best[0]:
                        best = (ba, sign, t)
            for te in fams:
                b = d[d[group] == te][[s, target]].dropna()
                yb = b[target].to_numpy() > 0
                if len(b) < 20 or yb.all() or (~yb).all():
                    continue
                pred = best[1] * b[s].to_numpy() > best[2]
                rows.append(dict(signal=s, train=tr, test=te, train_bacc=best[0], sign=best[1],
                                 test_bacc=0.5 * (pred[yb].mean() + (~pred[~yb]).mean()),
                                 test_auroc_signed=auroc(best[1] * b[s].to_numpy(), yb),
                                 test_spearman=spearmanr(b[s], b[target])[0]))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
def combine(d: pd.DataFrame, feats, group="mechanism", target="gain_proj_f1", model="logit") -> pd.DataFrame:
    """Leave-one-group-out prediction of gain > 0 and of the gain from several signals."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import QuantileTransformer
    out = []
    d = d.dropna(subset=[target])
    for g in sorted(d[group].dropna().unique()):
        tr, te = d[d[group] != g], d[d[group] == g]
        Xtr, Xte = tr[feats].to_numpy(float), te[feats].to_numpy(float)
        ytr, yte = tr[target].to_numpy(), te[target].to_numpy()
        if model == "logit":
            clf = make_pipeline(SimpleImputer(strategy="median"), QuantileTransformer(n_quantiles=200, output_distribution="normal"),
                                LogisticRegression(C=0.3, max_iter=2000))
            reg = make_pipeline(SimpleImputer(strategy="median"), QuantileTransformer(n_quantiles=200, output_distribution="normal"),
                                RidgeCV(alphas=np.logspace(-2, 3, 12)))
        else:
            clf = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=40)
            reg = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=40)
        if (ytr > 0).all() or (ytr <= 0).all():
            continue
        clf.fit(Xtr, ytr > 0)
        reg.fit(Xtr, ytr)
        p = clf.predict_proba(Xte)[:, 1]
        r = reg.predict(Xte)
        out.append(dict(held_out=g, n=len(te), frac_pos=float((yte > 0).mean()), auroc=auroc(p, yte > 0),
                        spearman_reg=spearmanr(r, yte)[0], spearman_prob=spearmanr(p, yte)[0],
                        brier=float(np.mean((p - (yte > 0)) ** 2)), mean_p=float(p.mean())))
        te = te.assign(_p=p, _r=r)
        out[-1]["_pred"] = te[["dataset_id", "proxy", "variant", "_p", "_r"]]
    return pd.DataFrame(out)


def reliability(p, y, bins=10) -> pd.DataFrame:
    q = pd.qcut(p, bins, duplicates="drop")
    return pd.DataFrame(dict(p=p, y=y, b=q)).groupby("b", observed=True).agg(p_mean=("p", "mean"), y_rate=("y", "mean"),
                                                                            n=("y", "size")).reset_index(drop=True)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/proxy/rq4_main")
    ap.add_argument("--out", default="docs/rq4/iter1")
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    run, out = ROOT / a.run, ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    df = load(run)
    df.to_parquet(out / "runs_enriched.parquet") if False else None
    meth = df[df.kind.isin(["pca", "ivae", "vae"])]
    sigs = [s for s in SIGNALS if s in df]
    truth = [t for t in TRUTH if t in df]
    summary = {}

    # --- gain landscape
    land = (df[df.kind != "none"].groupby(["kind", "variant", "learner"])
            .agg(n=("gain_proj_f1", "size"), gain_mean=("gain_proj_f1", "mean"), gain_med=("gain_proj_f1", "median"),
                 frac_pos=("gain_pos", "mean"), f1=("proj_f1", "mean"), f1_base=("proj_f1_base", "mean"),
                 span_r2=("span_r2", "mean")).reset_index())
    land.to_csv(out / "gain_landscape.csv", index=False)
    by_fam = (df[df.kind != "none"].groupby(["mechanism", "kind", "variant", "learner"])
              .agg(gain_mean=("gain_proj_f1", "mean"), frac_pos=("gain_pos", "mean"), n=("gain_pos", "size")).reset_index())
    by_fam.to_csv(out / "gain_by_family.csv", index=False)

    # --- 4.1 validity, pooled and per family, for the main unit: in-sample method proxies with pc_always
    units = {
        "ins_pc_always": meth[(meth.variant == "ins") & (meth.learner == "pc_always")],
        "ins_pc_nodes": meth[(meth.variant == "ins") & (meth.learner == "pc_nodes")],
        "lpo_pc_always": meth[(meth.variant == "lpo") & (meth.learner == "pc_always")],
        "all_pc_always": df[(df.kind != "none") & (df.learner == "pc_always") & (df.variant != "ins_s1")],
    }
    for name, d in units.items():
        v = validity(d, sigs + truth, n_boot=a.boot)
        v.to_csv(out / f"validity_{name}.csv", index=False)
        vf = pd.concat([validity(g, sigs + truth, n_boot=max(a.boot // 3, 50)).assign(mechanism=m)
                        for m, g in d.groupby("mechanism")])
        vf.to_csv(out / f"validity_{name}_by_family.csv", index=False)
        vr = pd.concat([validity(g, sigs + truth, n_boot=50).assign(u_role=m) for m, g in d.groupby("u_role")])
        vr.to_csv(out / f"validity_{name}_by_urole.csv", index=False)
        ww = within_world(d, sigs + truth)
        ww.to_csv(out / f"within_world_{name}.csv", index=False)
        tr = transfer(d, sigs + truth)
        tr.to_csv(out / f"transfer_{name}.csv", index=False)
        if name == "ins_pc_always":
            for grp in ("u_role", "d_bucket", "n_bucket", "pervasive", "kind"):
                transfer(d, sigs + truth, group=grp).to_csv(out / f"transfer_{name}_{grp}.csv", index=False)
        for tgt in ("gain_proj_fp", "gain_proj_fn", "gain_spurious_confounded"):
            validity(d, sigs + truth, target=tgt, n_boot=50).to_csv(out / f"validity_{name}_{tgt}.csv", index=False)

    # --- 4.4 combinations, leave-one-family-out and leave-one-u-role-out
    d = units["ins_pc_always"]
    feat_sets = {
        "baseline (world only)": ["n_samples", "n_observed", "g_edges_naive", "spec_excess_naive", "k"],
        "spectrum": ["spec_excess", "spec_top1", "spec_pr", "pspec_top1", "spec_drop", "spec_ratio", "top1_drop", "pr_drop"],
        "graph change": ["g_frac_removed", "g_rm_tri_frac", "g_rm_fp_frac", "g_added"],
        "encoder gap": ["gap_jacc", "gap_edges", "gap_restored_frac", "leakfree"],
        "all signals": [s for s in sigs if SIGNALS[s][0] not in ("baseline",)],
        "all + baseline": sigs,
    }
    comb_rows, preds = [], {}
    for grp in ("mechanism", "u_role"):
        for fs, feats in feat_sets.items():
            feats = [f for f in feats if f in d]
            for model in ("logit", "gbm"):
                c = combine(d, feats, group=grp, model=model)
                if len(c):
                    if grp == "mechanism" and fs == "all signals":
                        preds[model] = pd.concat(list(c["_pred"]))
                    comb_rows.append(c.drop(columns="_pred").assign(features=fs, model=model, split=grp))
    comb = pd.concat(comb_rows)
    comb.to_csv(out / "combine.csv", index=False)

    # reliability of the LOFO combined classifier
    for model, p in preds.items():
        m = d.merge(p, on=["dataset_id", "proxy", "variant"])
        reliability(m["_p"].to_numpy(), (m.gain_proj_f1 > 0).to_numpy()).to_csv(out / f"reliability_{model}.csv", index=False)
        m[["dataset_id", "proxy", "variant", "mechanism", "_p", "_r", "gain_proj_f1"]].to_csv(out / f"lofo_pred_{model}.csv", index=False)

    # --- 4.5 selection among the in-sample method proxies of each world (+ abstain = naive)
    if "gbm" in preds:
        m = d.merge(preds["logit"], on=["dataset_id", "proxy", "variant"])
        sel = []
        for w, g in m.groupby("dataset_id"):
            f1n = g.proj_f1_base.iloc[0]
            best_pred = g.loc[g._r.idxmax()]
            row = dict(dataset_id=w, mechanism=g.mechanism.iloc[0], naive=f1n, oracle_best=max(g.proj_f1.max(), f1n),
                       oracle_best_proxy=g.proj_f1.max(), random=g.proj_f1.mean(),
                       ivae_kq=g[(g.kind == "ivae") & (g.k_rel == 0)].proj_f1.mean(),
                       pick=best_pred.proj_f1, pick_or_abstain=best_pred.proj_f1 if best_pred._r > 0 else f1n,
                       pick_by_spec=g.loc[g.spec_excess.idxmin()].proj_f1 if g.spec_excess.notna().any() else np.nan)
            for s in ("spec_drop", "g_rm_fp_frac", "gap_jacc"):
                gg = g.dropna(subset=[s])
                if len(gg):
                    row[f"pick_by_{s}"] = gg.loc[(gg[s] * SIGNALS[s][1]).idxmax()].proj_f1
            sel.append(row)
        sel = pd.DataFrame(sel)
        sel.to_csv(out / "selection.csv", index=False)
        summary["selection_mean"] = sel.drop(columns=["dataset_id", "mechanism"]).mean().to_dict()
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("wrote", out)


if __name__ == "__main__":
    main()
