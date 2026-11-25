"""
Derived multi-environment data on a benchmark's reference DAG (experiment D): **derived data, flagged as such**.

The benchmarks of this batch have no auxiliary variable u. To test the iVAE itself, u must modulate the hidden
factors. Here the published DAG of a benchmark is kept, chosen nodes are hidden, and new data are drawn from
an SCM on that DAG in which the exogenous noise of the hidden nodes changes across environments:

* ``modulation="variance"``  per-environment variance only (the canonical identifiable iVAE recipe;
  no linear u-z correlation);
* ``modulation="mean"``      per-environment mean only (provably not enough for identifiability: rotation);
* ``modulation="both"``      mean and variance.

Mechanisms, noise and standardisation reuse :mod:`cei_ivae.synthetic.scm` (same equations as Chris's
generator), so results can be compared with his corpus; only the graph comes from the benchmark.

Non-node columns written with the data (candidate u's, the same as in :mod:`cei_ivae.synthetic.scm`):
``env`` (the true environment), ``env_coarse`` (environments merged into two groups: partly informative) and
``batch`` (an independent random label: negative control).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from ..synthetic.graphs import topological_order
from ..synthetic.scm import ENV_STRENGTHS, _Mechanism, _noise, _std
from .loaders import BenchmarkGraph

MODULATIONS = ("variance", "mean", "both")


@dataclass
class DeriveConfig:
    n_samples: int = 2000
    n_envs: int = 10
    modulation: str = "variance"
    env_strength: str = "strong"       # see cei_ivae.synthetic.scm.ENV_STRENGTHS
    mechanism: str = "linear"          # linear | additive | mlp | nonadditive | pnl
    noise: str = "gaussian"
    noise_frac: float = 0.5
    weight_range: tuple = (0.5, 2.0)

    def validate(self) -> None:
        assert self.modulation in MODULATIONS, self.modulation
        assert self.env_strength in ENV_STRENGTHS, self.env_strength
        assert 0 < self.noise_frac < 1


def derive_multienv(bg: BenchmarkGraph, hidden: Sequence[int], cfg: DeriveConfig, seed: int = 0) -> BenchmarkGraph:
    """New data on ``bg.A`` with environment-modulated hidden nodes ``hidden`` (indices into ``bg.names``).
    Returns a :class:`BenchmarkGraph` over *all* nodes (``reference_type="derived_dag"``); mask ``hidden`` when
    writing it (:func:`cei_ivae.benchmarks.build.write_dataset`)."""
    cfg.validate()
    rng = np.random.default_rng(seed)
    A = bg.A
    d = len(A)
    is_h = np.zeros(d, bool)
    is_h[list(hidden)] = True
    env = rng.integers(0, cfg.n_envs, cfg.n_samples)
    (vlo, vhi), mshift = ENV_STRENGTHS[cfg.env_strength]
    log_var = rng.uniform(np.log(vlo), np.log(vhi), (cfg.n_envs, d))
    means = rng.uniform(-mshift, mshift, (cfg.n_envs, d)) if mshift > 0 else np.zeros((cfg.n_envs, d))
    if cfg.modulation == "variance":
        means[:] = 0.0
    elif cfg.modulation == "mean":
        log_var[:] = 0.0
        if mshift == 0:                          # strength "none"/"weak" has no mean shift: use a unit range
            means = rng.uniform(-1.0, 1.0, (cfg.n_envs, d))
    log_var = np.where(is_h[None, :], log_var, 0.0)  # only the hidden nodes are modulated
    means = np.where(is_h[None, :], means, 0.0)

    X = np.zeros((cfg.n_samples, d))
    for j in topological_order(A):
        eps = means[env, j] + np.sqrt(np.exp(log_var[env, j])) * _noise(cfg.noise, cfg.n_samples, rng)
        pa = np.flatnonzero(A[:, j])
        if len(pa) == 0:
            x = eps
        else:
            mech = _Mechanism(cfg.mechanism, len(pa), rng, cfg.weight_range)
            if cfg.mechanism == "nonadditive":
                x = mech(X[:, pa], np.sqrt(cfg.noise_frac / (1 - cfg.noise_frac)) * _std(eps))
            else:
                f = mech(X[:, pa])
                f = f / (f.std() + 1e-12)
                x = np.sqrt(1 - cfg.noise_frac) * (f - f.mean()) + np.sqrt(cfg.noise_frac) * _std(eps)
                if cfg.mechanism == "pnl":
                    from ..synthetic.scm import _pnl_g
                    x = _pnl_g(_std(x))
        X[:, j] = _std(x)

    extra = pd.DataFrame({"env": [f"e{e:02d}" for e in env], "env_coarse": [f"g{e % 2}" for e in env],
                          "batch": [f"b{b:02d}" for b in rng.integers(0, cfg.n_envs, cfg.n_samples)]})
    info = dict(derived_from=bg.tag, source_reference_type=bg.reference_type, seed=seed,
                derive=dict(asdict(cfg), weight_range=list(cfg.weight_range)),
                modulated=[bg.names[h] for h in hidden])
    out = BenchmarkGraph(bg.bench_id, bg.graph_id, list(bg.names), X, A.copy(), "derived_dag", info=info, extra=extra)
    out.validate()
    return out
