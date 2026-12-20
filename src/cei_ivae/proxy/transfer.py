"""
Transfer sets of the common ground (``docs/COMMON_GROUND.md``, Section 5.3): root-masked benchmarks.

The masked datasets are built by ``scripts/prepare_benchmarks.py`` (benchmark batch of experiments/marcos,
ported with :mod:`cei_ivae.benchmarks`): one CSV + sidecar YAML + ``truth/<name>_truth.npz`` per dataset,
the masked root(s) being the hidden H and the latent projection over the other variables the target.
:func:`load_masked` turns one of them into a :class:`~cei_ivae.proxy.generator.ProxyDataset`, so the
sweep (``data.benchmarks`` in a config) scores it exactly like a synthetic world.

There is **no u** in these data: U is a single constant level, the context block is empty, iVAE rows
are meaningless (the iVAE reduces to a VAE) and PCA / VAE / xproj carry the proxy family.

Several masked datasets share one source graph (``source_graph`` column, e.g. ``B01/g03``): aggregate
and bootstrap by source graph, never per dataset (``common_analysis.paired_vs_naive(cluster=...)``).

Facts checked in the RQ2 audit: B01 = 10 SynTReN graphs of 20 nodes, N = 500, 54 masked datasets
(28 with one root masked, 26 with two), so 18-19 observed variables; G01 = 50 GraN-DAG graphs of 10 nodes,
N = 1000, 135 datasets (8-9 observed). In B01 the masked root is close to a copy of an observed root
(R^2(H | X) ~ 0.95): a leakage regime, a weak model of confounding.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import yaml

from ..synthetic.evaluate import Truth
from .generator import ProxyDataConfig, ProxyDataset


def benchmark_files(root: str | Path, sets: List[str]) -> List[Path]:
    """Sidecar YAMLs of ``root/<set>`` for each set such as ``"B01/mask1"``."""
    out = []
    for s in sets:
        out += sorted((Path(root) / s).glob("*.yaml"))
    return out


def load_masked(ypath: str | Path) -> ProxyDataset:
    ypath = Path(ypath)
    side = yaml.safe_load(ypath.read_text())
    names = side["observed"]
    X = pd.read_csv(ypath.with_suffix(".csv"))[names].to_numpy(float)
    X = (X - X.mean(0)) / (X.std(0) + 1e-12)
    truth = Truth(ypath.parent / side["ground_truth"]).align(names)
    notes = json.loads(side.get("notes") or "{}")
    n, d, q = X.shape[0], X.shape[1], truth.H.shape[1]
    cfg = ProxyDataConfig(n_samples=n, n_observed=d, n_hidden=q, hidden_children=1,
                          mechanism=f"bench_{notes.get('benchmark', 'unknown')}", n_envs=1, u_role="irrelevant")
    Xc = np.column_stack([X, np.ones(n)])
    res = truth.H - Xc @ np.linalg.lstsq(Xc, truth.H, rcond=None)[0]
    desc = dict(r2_h_given_x=float(np.mean(1 - res.var(0) / truth.H.var(0))) if q else np.nan,
                benchmark=notes.get("benchmark"), source_graph=f"{notes.get('benchmark')}/g{notes.get('graph_id')}",
                n_bidirected=int(np.triu(truth.confounded, 1).sum()))
    return ProxyDataset(X=X, U=np.ones((n, 1), np.float32), u=np.zeros(n, int), names=list(names), truth=truth,
                        config=cfg, seed=0, descriptors=desc)
