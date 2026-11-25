"""
Write a benchmark graph as a graph-corpus dataset, in the format of :mod:`cei_ivae.synthetic`, so that
:class:`cei_ivae.synthetic.evaluate.Truth`, its baselines and its scores work unchanged.

Per dataset ``<name>`` in ``out_dir``::

    <name>.csv                 sample_id + the observed columns (masked columns removed)
    <name>.yaml                sidecar: observed listed explicitly, aux_candidates: [] (no u in these data)
    truth/<name>_truth.npz     A (observed first, then hidden), hidden_idx, H, env, D, B, mag,
                               observed_names, hidden_names, config, params  (keys of cei_ivae.synthetic)
                               + reference_type, cpdag (unmasked datasets only)

Masking (to create hidden confounders with a known truth): ``hidden`` lists the columns to remove. The
reference over the remaining nodes is the latent projection (``D`` directed, ``B`` bidirected). When only
root nodes are masked, ``D`` is the induced DAG and the confounded pairs are the non-adjacent pairs of
children of a masked root. Masking a node with parents changes the target (see :func:`root_mask_sets`).
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

from ..metrics import skeleton
from ..synthetic.graphs import latent_projection, mag_skeleton
from .evaluate import dag_to_cpdag
from .loaders import BenchmarkGraph


def eligible_roots(A: np.ndarray, min_children: int = 2) -> List[int]:
    """Nodes without parents and with at least ``min_children`` children."""
    return [int(i) for i in np.flatnonzero((A.sum(0) == 0) & (A.sum(1) >= min_children))]


def root_mask_sets(A: np.ndarray, k: int, max_sets: int, seed: int = 0,
                   min_children: int = 2) -> List[Tuple[int, ...]]:
    """Up to ``max_sets`` distinct sets of ``k`` eligible roots to mask (deterministic given ``seed``)."""
    roots = eligible_roots(A, min_children)
    combos = list(itertools.combinations(roots, k))
    if len(combos) <= max_sets:
        return combos
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(combos), max_sets, replace=False))
    return [combos[i] for i in pick]


def dataset_name(bg: BenchmarkGraph, hidden: Sequence[int] = ()) -> str:
    tag = "full" if not hidden else "mask-" + "-".join(bg.names[h] for h in sorted(hidden))
    return f"{bg.tag}__{tag}"


def write_dataset(bg: BenchmarkGraph, out_dir: str | Path, hidden: Sequence[int] = (),
                  source_info: Optional[dict] = None, aux_candidates: Sequence[str] = (),
                  name_suffix: str = "") -> Path:
    """Write ``bg`` with the columns ``hidden`` masked. Returns the CSV path. Idempotent.

    ``aux_candidates``: non-node columns of ``bg.extra`` offered to the pipeline as u (default none).
    If ``bg.extra`` has an ``env`` column, its codes are stored as the truth's ``env`` (the true environment).
    """
    out_dir = Path(out_dir)
    (out_dir / "truth").mkdir(parents=True, exist_ok=True)
    hidden = sorted(int(h) for h in hidden)
    d = len(bg.names)
    obs = [i for i in range(d) if i not in set(hidden)]
    perm = obs + hidden
    A = bg.A[np.ix_(perm, perm)]
    p, K = len(obs), len(hidden)
    hid_idx = np.arange(p, p + K)
    obs_names = [bg.names[i] for i in obs]
    hid_names = [bg.names[i] for i in hidden]
    _, D, B = latent_projection(A, hid_idx)
    mag = mag_skeleton(A, hid_idx) if K else skeleton(A[:p, :p])
    name = dataset_name(bg, hidden) + name_suffix
    missing = set(aux_candidates) - set([] if bg.extra is None else bg.extra.columns)
    if missing:
        raise ValueError(f"aux candidates not in bg.extra: {sorted(missing)}")
    env = (pd.factorize(bg.extra["env"])[0] if bg.extra is not None and "env" in bg.extra
           else np.zeros(len(bg.X), dtype=int))

    df = pd.DataFrame(bg.X[:, obs], columns=obs_names)
    df.insert(0, "sample_id", [f"S{i:05d}" for i in range(len(df))])
    if bg.extra is not None:            # non-node columns (not observed, not u unless listed in aux_candidates)
        for c in bg.extra.columns:
            df[c] = bg.extra[c].to_numpy()
    csv = out_dir / f"{name}.csv"
    df.to_csv(csv, index=False)

    config = dict(benchmark=bg.bench_id, graph_id=bg.graph_id, masking="roots" if K else "none",
                  hidden=hid_names, reference_type=bg.reference_type, n_samples=len(df), **bg.info,
                  extra_columns=[] if bg.extra is None else list(bg.extra.columns))
    params = dict(source=source_info or {},
                  hidden_has_parents=[bool(A[:, h].any()) for h in hid_idx],
                  hidden_n_children=[int(A[h].sum()) for h in hid_idx])
    extra = {}
    if not K and bg.reference_type != "cyclic":   # CPDAG = PC target only for a DAG with nothing hidden
        extra["cpdag"] = dag_to_cpdag(A)
    np.savez_compressed(
        out_dir / "truth" / f"{name}_truth.npz",
        A=A, hidden_idx=hid_idx, H=bg.X[:, hidden].reshape(len(df), K), env=env,
        D=D, B=B, mag=mag, observed_names=np.array(obs_names), hidden_names=np.array(hid_names, dtype=str),
        config=np.array(json.dumps(config)), params=np.array(json.dumps(params)),
        reference_type=np.array(bg.reference_type), **extra,
    )
    sidecar = dict(name=name, id_column="sample_id", observed=obs_names, aux_candidates=list(aux_candidates),
                   preprocessing=[{"name": "standardize"}], ground_truth=f"truth/{name}_truth.npz",
                   notes=json.dumps(config))
    (out_dir / f"{name}.yaml").write_text(yaml.safe_dump(sidecar, sort_keys=False))
    return csv
