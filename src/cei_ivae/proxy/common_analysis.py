"""
Aggregation of the common-ground sweep (``docs/COMMON_GROUND.md``, Sections 4.3 and 7).

    from cei_ivae.proxy import analysis as A, common_analysis as CA
    df = A.load_runs("results/proxy/cg_core")
    w = CA.world_average(df)                       # model seeds averaged within each world first
    w = CA.add_naive_pairing(w)                    # naive PC on the same world, N, CI test, u-context
    CA.paired_summary(w, by=["mechanism", "hidden_children", "n_used"])   # mean ΔF1, world bootstrap, won/lost
    w = CA.add_delta_ref(w)                        # gap to the leak-free (noisy-oracle) curve
    CA.table1(w)                                   # skeleton F1 per method row and regime column
    CA.stability("results/proxy/cg_core", w)       # Jaccard native vs shear/rotate, seed a vs b, by class

Units and pairing rules (fixed by the common ground)
* The unit is the **world** (``world_id``: graph + parameters + the full draw). A row of runs.csv is one
  (world, N, proxy, model seed, learner, CI test, alpha, u-context, correction); model seeds are averaged
  within a world before anything else.
* Every method is paired with **naive PC** (``kind == none``, ``learner == pc_always``) on the same
  dataset (world and N), CI test, alpha and u-context. Score-based learners (``ci_test == "bic"``) are
  paired with naive PC under the column's CI-test policy (Fisher-z in linear worlds, GCM otherwise).
* Intervals are percentile bootstraps over worlds (clusters): masked benchmarks cluster by source graph.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

METHOD_KEYS = ["proxy", "kind", "k", "encoder", "transform", "learner", "ci_test", "alpha", "condition_on_u",
               "correction"]
DATASET_KEYS = ["dataset_id", "world_id", "n_used"]
METRICS = ["skel_f1", "skel_precision", "skel_recall", "T_recall", "C_linked_share", "O_linked_share",
           "skel_strict_f1", "proj_f1", "ahp", "ahr", "cpdag_shd", "cset_f1", "span_r2", "span_r2_pair",
           "leak_edges", "leak_nonadj", "mcc", "seconds"]


def ci_test_policy(mechanism: str) -> str:
    """CI test of a Table 1 column: Fisher-z in linear-Gaussian columns, GCM (RFF ridge) in MLP columns."""
    return "fisherz" if str(mechanism).startswith(("linear", "bench")) else "gcm"


def _fill(d: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    d = d.copy()
    for c in cols:
        if c in d and d[c].dtype.kind in "fc":
            d[c] = d[c].fillna(-1.0)
        elif c in d:
            d[c] = d[c].fillna("")
    return d


def world_average(df: pd.DataFrame, metrics: Sequence[str] = METRICS) -> pd.DataFrame:
    """One row per (dataset, method): the mean over model seeds, with ``n_model_seeds``."""
    keys = [c for c in DATASET_KEYS + METHOD_KEYS if c in df.columns]
    extra = [c for c in ("mechanism", "hidden_children", "expected_degree", "graph", "u_role", "n_observed",
                         "desc_r2_sortability", "desc_r2_h_given_x", "r2_target", "output") if c in df.columns]
    m = [c for c in metrics if c in df.columns]
    d = _fill(df, keys)
    g = d.groupby(keys, dropna=False)
    out = g[m].mean()
    out["n_model_seeds"] = g.size()
    first = g[extra].first() if extra else None
    out = out.join(first) if first is not None else out
    return out.reset_index()


def add_naive_pairing(w: pd.DataFrame, metrics: Sequence[str] = ("skel_f1", "T_recall", "C_linked_share",
                                                                  "O_linked_share")) -> pd.DataFrame:
    """Add ``<m>_naive`` and ``d_<m> = <m> - <m>_naive`` (paired with naive PC, see the module docstring)."""
    w = w.copy()
    naive = w[(w.kind == "none") & (w.learner == "pc_always") & (w.correction.isin(["none", ""]))]
    on = ["dataset_id", "ci_test", "alpha", "condition_on_u"]
    nb = naive[on + list(metrics)].drop_duplicates(on).rename(columns={m: f"{m}_naive" for m in metrics})
    w["_test"] = np.where(w.ci_test == "bic", w.get("mechanism", "linear").map(ci_test_policy), w.ci_test)
    w["_alpha"] = np.where(w.ci_test == "bic", 0.01, w.alpha)
    out = w.merge(nb.rename(columns={"ci_test": "_test", "alpha": "_alpha"}), on=["dataset_id", "_test", "_alpha",
                                                                                "condition_on_u"], how="left")
    for m in metrics:
        out[f"d_{m}"] = out[m] - out[f"{m}_naive"]
    return out.drop(columns=["_test", "_alpha"])


def bootstrap_ci(values: np.ndarray, clusters: np.ndarray, n_boot: int = 2000, seed: int = 0,
                 level: float = 0.95):
    """Percentile CI of the mean of ``values``, resampling clusters (worlds / source graphs)."""
    v = pd.Series(values).groupby(np.asarray(clusters)).mean().to_numpy()
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def paired_summary(w: pd.DataFrame, by: Sequence[str] = ("mechanism", "hidden_children", "n_used"),
                   metric: str = "skel_f1", cluster: str = "world_id", n_boot: int = 2000,
                   tol: float = 1e-9) -> pd.DataFrame:
    """Per method and regime: mean ``metric``, mean ΔF1 vs naive with its cluster-bootstrap 95% CI, and the
    shares of worlds won / lost / tied against naive PC."""
    d = f"d_{metric}"
    if d not in w:
        w = add_naive_pairing(w, (metric,))
    keys = [c for c in METHOD_KEYS if c in w] + [c for c in by if c in w]
    rows = []
    for k, g in w.groupby(keys, dropna=False):
        lo, hi = bootstrap_ci(g[d].to_numpy(), g[cluster].to_numpy(), n_boot)
        per_world = g.groupby(cluster)[d].mean()
        rows.append({**dict(zip(keys, k if isinstance(k, tuple) else (k,))), metric: g[metric].mean(),
                     f"mean_{d}": g[d].mean(), "ci_lo": lo, "ci_hi": hi, "n_worlds": int(per_world.notna().sum()),
                     "won": float((per_world > tol).mean()), "lost": float((per_world < -tol).mean()),
                     "tied": float((per_world.abs() <= tol).mean())})
    return pd.DataFrame(rows)


def add_delta_ref(w: pd.DataFrame, metric: str = "skel_f1", r2: str = "span_r2_pair") -> pd.DataFrame:
    """Δ_ref = metric(proxy) - metric_ref(R^2(H | ẑ)): the leak-free reference is the noisy-oracle curve of
    the same dataset, learner, CI test, alpha and u-context (correction off, native), anchored by naive PC
    at R^2 = 0 and the oracle at its own R^2 (= 1), linearly interpolated at the proxy's own R^2.

    ``ref_between_anchor``: True when the proxy's R^2 lies below the lowest noisy-oracle point, i.e. the
    reference is the straight line to the naive anchor (RQ2's analysis clamped there instead)."""
    w = w.copy()
    key = ["dataset_id", "learner", "ci_test", "alpha", "condition_on_u"]
    ref_rows = w[(w.kind.isin(["noisy_oracle", "oracle"])) & (w["transform"].isin(["none", ""])) &
                 (w.correction.isin(["none", ""]))]
    naive = w[(w.kind == "none") & (w.correction.isin(["none", ""]))]
    curves: Dict[tuple, tuple] = {}
    for k, g in ref_rows.groupby(key, dropna=False):
        x = g[r2].to_numpy(float)
        y = g[metric].to_numpy(float)
        nv = naive
        for c, v in zip(key, k):
            nv = nv[nv[c] == v]
        lowest = float(np.nanmin(x[g.kind.to_numpy() == "noisy_oracle"])) if (g.kind == "noisy_oracle").any() \
            else np.nan
        if len(nv):
            x, y = np.r_[0.0, x], np.r_[nv[metric].mean(), y]
        o = np.argsort(x)
        curves[k] = (x[o], y[o], lowest)
    refs, below = [], []
    for _, r in w.iterrows():
        c = curves.get(tuple(r[c] for c in key))
        if c is None or not np.isfinite(r.get(r2, np.nan)) or r.kind in ("none", "oracle", "noisy_oracle"):
            refs.append(np.nan); below.append(False)
            continue
        refs.append(float(np.interp(r[r2], c[0], c[1])))
        below.append(bool(np.isfinite(c[2]) and r[r2] < c[2]))
    w[f"{metric}_ref"] = refs
    w[f"delta_ref_{metric}"] = w[metric] - w[f"{metric}_ref"]
    w["ref_between_anchor"] = below
    return w


# ----------------------------------------------------------------------------
# tables
# ----------------------------------------------------------------------------
TABLE1_COLUMNS = ("mechanism", "hidden_children")


def table1(w: pd.DataFrame, n: int = 5000, metric: str = "skel_f1", policy: bool = True,
           n_boot: int = 2000) -> pd.DataFrame:
    """Table 1: ``metric`` with its world-bootstrap 95% interval, per method row (proxy x learner x
    correction) and regime column (mechanism x children per confounder), at N = ``n``; plus the share of
    worlds where the row beats naive PC (``won``). With ``policy`` only the CI test of each column's policy
    is kept (score-based rows are kept as they are)."""
    d = w[w.n_used == n].copy()
    if policy and "mechanism" in d:
        pol = d.mechanism.map(ci_test_policy)
        d = d[(d.ci_test == pol) | (d.ci_test == "bic")]
    d = add_naive_pairing(d, (metric,)) if f"d_{metric}" not in d else d
    rows = []
    rk = [c for c in ("proxy", "learner", "correction", "condition_on_u") if c in d]
    for k, g in d.groupby(rk + list(TABLE1_COLUMNS), dropna=False):
        lo, hi = bootstrap_ci(g[metric].to_numpy(), g.world_id.to_numpy(), n_boot)
        pw = g.groupby("world_id")[f"d_{metric}"].mean()
        rows.append({**dict(zip(rk + list(TABLE1_COLUMNS), k)), metric: g[metric].mean(), "lo": lo, "hi": hi,
                     "won": float((pw > 1e-9).mean()) if len(pw) else np.nan})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t["cell"] = t.apply(lambda r: f"{r[metric]:.2f} [{r.lo:.2f}, {r.hi:.2f}]", axis=1)
    piv = t.pivot_table(index=rk, columns=list(TABLE1_COLUMNS), values="cell", aggfunc="first")
    piv.columns = [" c=".join(str(v) for v in c) for c in piv.columns]
    won = t.groupby(rk).won.mean().rename("share_won_vs_naive")
    return piv.join(won)


def table2(w: pd.DataFrame, n: int = 5000, children: int = 10) -> pd.DataFrame:
    """Table 2 (mechanism decomposition) at the centre cell: recall on T, C- and O-linked shares, R^2 and
    leakage, Δ_ref, orientation on common adjacencies (Jaccard under shear comes from :func:`stability`)."""
    d = w[(w.n_used == n) & (w.hidden_children == children)]
    if "mechanism" in d:
        d = d[(d.ci_test == d.mechanism.map(ci_test_policy)) | (d.ci_test == "bic")]
    cols = [c for c in ("T_recall", "C_linked_share", "O_linked_share", "span_r2_pair", "leak_edges",
                        "delta_ref_skel_f1", "ahp", "ahr", "skel_f1") if c in d]
    keys = [c for c in ("mechanism", "proxy", "learner", "correction") if c in d]
    return d.groupby(keys, dropna=False)[cols].mean().round(3)


# ----------------------------------------------------------------------------
# stability (RQ3)
# ----------------------------------------------------------------------------
def _truth_for(row: pd.Series):
    from .generator import ProxyDataConfig, make_dataset
    from dataclasses import fields
    known = {f.name for f in fields(ProxyDataConfig)}
    cfg = {k: (None if (k == "n_eval" and (pd.isna(row[k]) or row[k] == -1)) else row[k])
           for k in known if k in row.index}
    for k in ("n_samples", "n_observed", "n_hidden", "hidden_children", "n_envs"):
        if k in cfg and cfg[k] is not None:
            cfg[k] = int(cfg[k])
    if cfg.get("n_eval") is not None:
        cfg["n_eval"] = int(cfg["n_eval"])
    return make_dataset(ProxyDataConfig(**cfg), int(row["data_seed"])).truth


def stability(out: str | Path, runs: pd.DataFrame, against: Iterable[str] = ("shear", "rotate"),
              seeds: bool = True) -> pd.DataFrame:
    """Jaccard distance between skeletons, with flips split by pair class (T, C, O):
    native vs each transform in ``against`` (same world, N, proxy, model seed, learner key), and, with
    ``seeds``, model seed a vs seed b of the same native proxy. Reads ``adj/<job_id>.npz``; ``runs`` is the
    raw runs.csv (it needs ``job_id``)."""
    from .scoring import flips_by_class
    out = Path(out)
    r = runs.copy()
    r["_key"] = (r.learner.astype(str) + "|" + r.ci_test.astype(str) + "|" + r.alpha.astype(str) + "|" +
                 r.condition_on_u.astype(int).astype(str) + "|" + r.correction.astype(str))
    base = ["dataset_id", "kind", "k", "encoder", "r2_target", "_key"]
    base = [c for c in base if c in r]
    r = _fill(r, base + ["transform"])
    truths: Dict[str, object] = {}
    rows = []

    def load(job, key):
        f = out / "adj" / f"{job}.npz"
        if not f.exists():
            return None
        z = np.load(f)
        return z[key] if key in z else None

    def truth(row):
        if row.dataset_id not in truths:
            truths[row.dataset_id] = _truth_for(row)
        return truths[row.dataset_id]

    for k, g in r.groupby(base, dropna=False):
        nat = g[g["transform"] == "none"]
        for t in against:
            alt = g[g["transform"] == t]
            for _, a in nat.iterrows():
                b = alt[alt.model_seed == a.model_seed]
                if b.empty:
                    continue
                A, B = load(a.job_id, a._key), load(b.iloc[0].job_id, a._key)
                if A is None or B is None:
                    continue
                rows.append(dict(zip(base, k), comparison=f"native_vs_{t}", world_id=a.get("world_id"),
                                 **flips_by_class(truth(a), A, B)))
        if seeds and len(nat) > 1:
            nat = nat.sort_values("model_seed")
            for (_, a), (_, b) in zip(nat.iloc[:-1].iterrows(), nat.iloc[1:].iterrows()):
                A, B = load(a.job_id, a._key), load(b.job_id, a._key)
                if A is None or B is None:
                    continue
                rows.append(dict(zip(base, k), comparison="seed_vs_seed", world_id=a.get("world_id"),
                                 **flips_by_class(truth(a), A, B)))
    return pd.DataFrame(rows)
