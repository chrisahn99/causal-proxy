"""
Helpers to analyse ``runs.csv`` of a proxy sweep. They are starting points, not a fixed analysis.

    from cei_ivae.proxy import analysis as A
    df = A.load_runs("results/proxy/smoke")
    df = A.add_gain(df, ["proj_f1", "proj_fp", "proj_fn"])     # gain over naive discovery
    A.summarize(df, by=["proxy", "learner"], metrics=["proj_f1", "gain_proj_f1"])
    A.matched(df, "span_r2", groups="kind", metric="proj_f1")   # compare proxies at matched R^2(H|ẑ)
    A.predictive_validity(df, ["spec_excess", "copy_r2_max"], target="gain_proj_f1")
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PAIR_ON = ["dataset_id", "learner", "ci_test", "alpha", "condition_on_u"]


def load_runs(out: str | Path) -> pd.DataFrame:
    """``runs.csv`` of a sweep directory (or the concatenation of its parts if not collected yet)."""
    out = Path(out)
    if (out / "runs.csv").exists():
        return pd.read_csv(out / "runs.csv")
    from .sweep import collect
    return collect(out, verbose=False)


def add_gain(df: pd.DataFrame, metrics: Sequence[str] = ("proj_f1",), baseline: Optional[Dict] = None,
             on: Sequence[str] = PAIR_ON) -> pd.DataFrame:
    """Add ``<m>_base`` and ``gain_<m> = <m> - <m>_base`` for each metric, where the baseline row is the
    one matching ``baseline`` (default: ``kind == "none"``, i.e. naive discovery) on the same world,
    learner, test, alpha and u-conditioning."""
    baseline = baseline or {"kind": "none"}
    on = [c for c in on if c in df.columns]
    d = df.copy()
    keys = [f"_{c}" for c in on]
    for c in on:                                     # NaN alpha (GES) must still match
        d[f"_{c}"] = d[c].fillna(-1) if d[c].dtype.kind in "fc" else d[c]
    m = np.ones(len(d), bool)
    for k, v in baseline.items():
        m &= (d[k] == v).to_numpy()
    base = (d.loc[m, keys + list(metrics)].drop_duplicates(keys)
            .rename(columns={x: f"{x}_base" for x in metrics}))
    out = d.merge(base, on=keys, how="left").drop(columns=keys)
    for x in metrics:
        out[f"gain_{x}"] = out[x] - out[f"{x}_base"]
    return out


def summarize(df: pd.DataFrame, by: Sequence[str], metrics: Sequence[str]) -> pd.DataFrame:
    """Mean, standard error and count of each metric per group."""
    g = df.groupby(list(by), dropna=False)[list(metrics)]
    mean, sem, n = g.mean(), g.sem(), g.size()
    res = pd.concat({"mean": mean, "sem": sem}, axis=1)
    res.columns = [f"{m}_{s}" for s, m in res.columns]
    res["n"] = n
    return res.reset_index()


def matched(df: pd.DataFrame, match_on: str = "span_r2", groups: str = "kind", metric: str = "proj_f1",
            bins: Sequence[float] = (0, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0001)) -> pd.DataFrame:
    """Table of ``metric`` per bin of ``match_on`` (rows) and ``groups`` (columns): compare groups at
    matched proxy quality."""
    d = df.dropna(subset=[match_on]).copy()
    d["bin"] = pd.cut(d[match_on], list(bins), right=False)
    return d.pivot_table(index="bin", columns=groups, values=metric, aggfunc="mean", observed=False)


def _auroc(score: np.ndarray, label: np.ndarray) -> float:
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def predictive_validity(df: pd.DataFrame, signals: Sequence[str], target: str = "gain_proj_f1",
                        group: Optional[str] = None) -> pd.DataFrame:
    """Spearman correlation of each signal with ``target`` and AUROC of the signal for ``target > 0``
    (optionally per ``group``, e.g. ``mechanism`` to check transfer across generator families)."""
    rows = []
    groups = [(None, df)] if group is None else list(df.groupby(group))
    for gv, d in groups:
        for s in signals:
            x = d[[s, target]].dropna()
            if len(x) < 5:
                continue
            rho, p = spearmanr(x[s], x[target])
            rows.append({**({group: gv} if group else {}), "signal": s, "n": len(x), "spearman": rho, "p": p,
                         "auroc_gain_pos": _auroc(x[s].to_numpy(), (x[target] > 0).to_numpy())})
    return pd.DataFrame(rows)


def plot_metric(df: pd.DataFrame, x: str, y: str, hue: str, ax=None, logx: bool = False, **filters):
    """Mean of ``y`` against ``x``, one line per ``hue`` level, with standard-error bars.
    ``filters``: column=value restrictions, e.g. ``learner="pc_always"``."""
    import matplotlib.pyplot as plt
    d = df
    for k, v in filters.items():
        d = d[d[k] == v]
    ax = ax or plt.gca()
    for h, g in d.groupby(hue):
        s = g.groupby(x)[y].agg(["mean", "sem"]).reset_index()
        ax.errorbar(s[x], s["mean"], yerr=s["sem"], marker="o", capsize=3, label=str(h))
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.legend(title=hue, fontsize=8)
    return ax


def edge_stability(out: str | Path, job_ids: Sequence[str], key: str) -> np.ndarray:
    """Frequency of each X-X edge (skeleton) across jobs, e.g. the model seeds of one proxy on one world.
    ``key`` is ``"<learner>|<ci_test>|<alpha>|<condition_on_u 0/1>"`` as stored in ``adj/*.npz``."""
    mats = []
    for j in job_ids:
        f = np.load(Path(out) / "adj" / f"{j}.npz")
        if key in f:
            A = f[key]
            mats.append(((A + A.T) > 0).astype(float))
    return np.mean(mats, axis=0) if mats else np.array([])
