"""
Data generator of the learned-confounder-proxy study.

It wraps the generic SCM generator (:mod:`cei_ivae.synthetic.scm`) in the "textbook" confounder
setting that the study needs, and adds the **causal role of the auxiliary variable u** as a knob.

The world is always

* ``q = n_hidden`` hidden confounders H (root nodes), mutually independent given u;
* a sparse DAG over the ``d = n_observed`` observed variables X (``expected_degree``);
* each confounder has ``hidden_children`` observed children (the *pervasiveness* knob);
* mechanisms ``linear`` (linear-Gaussian with ``noise="gaussian"``) or non-linear (``additive``,
  ``mlp``, ...), shared by H -> X and X -> X edges;
* an auxiliary variable u with ``n_envs`` levels whose **role** is chosen by ``u_role``:

=============  ===============================================================================
``u_role``     meaning (see Section 2.6 of the literature report)
=============  ===============================================================================
``A``          u -> H only: u modulates the confounders, the X-X mechanisms ignore u (iVAE setting)
``B``          u -> H and u -> X: u also shifts the noise of every observed variable
``C``          u is a collider: a discretised child of the confounders and of one observed X
``D``          u -> X only: u confounds the observed variables but leaves H alone
``E``          H is (almost) a function of u: big per-level means, ~no within-level variance
``xfunc``      negative control: u is a discretised noisy copy of one observed variable
``irrelevant`` negative control: u is independent of everything
=============  ===============================================================================

``modulation`` says *how* u acts on its targets: ``variance`` (identifiable recipe, zero linear
u-H correlation), ``mean`` (provably non-identifiable for a Gaussian prior), or ``both``.
Role ``E`` forces the ``degenerate`` modulation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from typing import List, Optional

import numpy as np

from ..synthetic.evaluate import Truth
from ..synthetic.scm import SCMConfig, SyntheticDataset, describe, generate

U_ROLES = ("A", "B", "C", "D", "E", "xfunc", "irrelevant")
MODULATIONS = ("variance", "mean", "both")
_ENV_TARGET = {"A": "hidden", "B": "all", "C": "none", "D": "observed", "E": "hidden",
               "xfunc": "none", "irrelevant": "none"}


@dataclass
class ProxyDataConfig:
    """Knobs of one synthetic world. Every field can be swept in a sweep config (``data.grid``)."""

    n_samples: int = 5000
    n_observed: int = 10          # d
    n_hidden: int = 3             # q
    hidden_children: int = 5      # children per confounder (pervasiveness)
    expected_degree: float = 2.0  # of the X-X DAG
    graph: str = "er"
    mechanism: str = "linear"
    noise: str = "gaussian"
    noise_frac: float = 0.5
    hidden_strength: float = 1.0
    n_envs: int = 10              # levels of u
    env_strength: str = "medium"  # none | weak | medium | strong
    modulation: str = "variance"  # variance | mean | both
    u_role: str = "A"

    def validate(self) -> None:
        assert self.u_role in U_ROLES, f"u_role must be one of {U_ROLES}"
        assert self.modulation in MODULATIONS, f"modulation must be one of {MODULATIONS}"
        assert self.hidden_children <= self.n_observed, "hidden_children > n_observed"

    def is_valid(self) -> bool:
        try:
            self.validate()
            return True
        except AssertionError:
            return False

    def to_dict(self) -> dict:
        return asdict(self)

    def scm_config(self) -> SCMConfig:
        return SCMConfig(
            n_samples=self.n_samples, n_observed=self.n_observed, n_hidden=self.n_hidden,
            masking="confounder", hidden_children=self.hidden_children, graph=self.graph,
            expected_degree=self.expected_degree, mechanism=self.mechanism, noise=self.noise,
            noise_frac=self.noise_frac, hidden_strength=self.hidden_strength, n_envs=self.n_envs,
            env_strength=self.env_strength, env_target=_ENV_TARGET[self.u_role],
            env_modulation="degenerate" if self.u_role == "E" else self.modulation)


@dataclass
class ProxyDataset:
    """One generated world: what the methods see (X, U) and what only the evaluation sees (truth)."""

    X: np.ndarray                 # (n, d) observed variables, standardised
    U: np.ndarray                 # (n, n_levels) one-hot auxiliary variable
    u: np.ndarray                 # (n,) integer level of u
    names: List[str]              # observed variable names
    truth: Truth                  # DAG, latent projection, hidden values H, footprints
    config: ProxyDataConfig
    seed: int
    descriptors: dict = field(default_factory=dict)
    raw: Optional[SyntheticDataset] = None

    @property
    def H(self) -> np.ndarray:
        return self.truth.H

    @property
    def q(self) -> int:
        return self.truth.H.shape[1]

    @property
    def dataset_id(self) -> str:
        return dataset_id(self.config, self.seed)


def dataset_id(config: ProxyDataConfig, seed: int) -> str:
    c = config
    tag = (f"d{c.n_observed}_q{c.n_hidden}_c{c.hidden_children}_n{c.n_samples}_{c.mechanism}_"
           f"{c.modulation}_u{c.u_role}_s{seed}")
    h = hashlib.sha1(json.dumps({**c.to_dict(), "seed": seed}, sort_keys=True).encode()).hexdigest()[:6]
    return f"{tag}_{h}"


def _quantile_bins(v: np.ndarray, n: int) -> np.ndarray:
    edges = np.quantile(v, np.linspace(0, 1, n + 1)[1:-1])
    return np.searchsorted(edges, v)


def _std(v: np.ndarray) -> np.ndarray:
    return (v - v.mean()) / (v.std() + 1e-12)


def make_dataset(config: ProxyDataConfig, seed: int = 0) -> ProxyDataset:
    """Generate one world. Deterministic given ``(config, seed)``."""
    config.validate()
    ds = generate(config.scm_config(), seed)
    X = ds.df[ds.observed_names].to_numpy(dtype=float)
    rng = np.random.default_rng([seed, 7919])
    role = config.u_role
    if role in ("A", "B", "D", "E"):
        u = ds.env.astype(int)
    elif role == "C":     # collider: child of all confounders and of one observed variable
        j = int(rng.integers(X.shape[1]))
        s = _std(ds.H.sum(1) / np.sqrt(max(ds.H.shape[1], 1))) + _std(X[:, j]) + 0.3 * rng.standard_normal(len(X))
        u = _quantile_bins(s, config.n_envs)
    elif role == "xfunc":
        j = int(rng.integers(X.shape[1]))
        u = _quantile_bins(X[:, j] + 0.1 * rng.standard_normal(len(X)), config.n_envs)
    else:                 # irrelevant
        u = rng.integers(0, config.n_envs, len(X))
    levels, u = np.unique(u, return_inverse=True)
    U = np.eye(len(levels), dtype=np.float32)[u]
    truth = Truth.from_dataset(ds)
    desc = describe(ds)
    desc.update(u_levels=int(len(levels)))
    return ProxyDataset(X=X, U=U, u=u, names=list(ds.observed_names), truth=truth, config=config, seed=seed,
                        descriptors=desc, raw=ds)


def expand_data_grid(grid: dict, fixed: Optional[dict] = None, seeds=(0,)) -> List[tuple]:
    """Cartesian product of ``grid`` (dict of lists) on top of ``fixed`` -> list of ``(config, seed)``.

    Invalid combinations (e.g. more children per confounder than observed variables) are dropped."""
    import itertools
    fixed = dict(fixed or {})
    keys = list(grid)
    out = []
    for values in itertools.product(*[grid[k] if isinstance(grid[k], list) else [grid[k]] for k in keys]):
        cfg = replace(ProxyDataConfig(), **fixed, **dict(zip(keys, values)))
        if not cfg.is_valid():
            continue
        out += [(cfg, int(s)) for s in seeds]
    return out
