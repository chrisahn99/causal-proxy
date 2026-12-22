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
    n_eval: Optional[int] = None  # nested sample sizes: use the first n_eval of the n_samples rows

    # fields added after the first sweeps: left out of dataset ids while at their default, so that the ids
    # (and hence resumable job ids) of older configs do not change
    _LATE_DEFAULTS = {"n_eval": None}

    def validate(self) -> None:
        assert self.u_role in U_ROLES, f"u_role must be one of {U_ROLES}"
        assert self.modulation in MODULATIONS, f"modulation must be one of {MODULATIONS}"
        assert self.hidden_children <= self.n_observed, "hidden_children > n_observed"
        assert self.n_eval is None or 0 < self.n_eval <= self.n_samples, "n_eval must be in (0, n_samples]"

    def is_valid(self) -> bool:
        try:
            self.validate()
            return True
        except AssertionError:
            return False

    def to_dict(self) -> dict:
        return asdict(self)

    def id_dict(self) -> dict:
        """``to_dict`` without the late fields left at their default (see ``_LATE_DEFAULTS``)."""
        return {k: v for k, v in asdict(self).items()
                if not (k in self._LATE_DEFAULTS and v == self._LATE_DEFAULTS[k])}

    @property
    def n_used(self) -> int:
        return self.n_samples if self.n_eval is None else int(self.n_eval)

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
    nest = "" if c.n_eval is None else f"_e{c.n_eval}"
    tag = (f"d{c.n_observed}_q{c.n_hidden}_c{c.hidden_children}_n{c.n_samples}{nest}_{c.mechanism}_"
           f"{c.modulation}_u{c.u_role}_s{seed}")
    h = hashlib.sha1(json.dumps({**c.id_dict(), "seed": seed}, sort_keys=True).encode()).hexdigest()[:6]
    return f"{tag}_{h}"


def _quantile_bins(v: np.ndarray, n: int) -> np.ndarray:
    edges = np.quantile(v, np.linspace(0, 1, n + 1)[1:-1])
    return np.searchsorted(edges, v)


def _std(v: np.ndarray) -> np.ndarray:
    return (v - v.mean()) / (v.std() + 1e-12)


def world_id(config: ProxyDataConfig, seed: int) -> str:
    """Id of the *world* (graph, parameters and the full ``n_samples`` draw), shared by its nested prefixes.
    It is the dataset id of the config with ``n_eval`` unset."""
    return dataset_id(replace(config, n_eval=None), seed)


def _prefix(ds: SyntheticDataset, n: int) -> SyntheticDataset:
    """The first ``n`` rows of a draw, re-standardised (the same world, a smaller sample)."""
    if n >= len(ds.df):
        return ds
    df = ds.df.iloc[:n].reset_index(drop=True).copy()
    obs = ds.observed_names
    df[obs] = (df[obs] - df[obs].mean()) / df[obs].std(ddof=0).replace(0, 1)
    H = ds.H[:n]
    H = (H - H.mean(0)) / np.where(H.std(0) > 1e-12, H.std(0), 1.0)
    return replace(ds, df=df, H=H, env=ds.env[:n])


def make_dataset(config: ProxyDataConfig, seed: int = 0) -> ProxyDataset:
    """Generate one world. Deterministic given ``(config, seed)``.

    **Nested sample sizes.** The SCM draws its parameters after the sample of u, so two configs that differ
    only in ``n_samples`` share the graph but *not* the loadings or the environment variances. To score one
    world at several N, set ``n_samples`` to the largest N and ``n_eval`` to the N used: every ``n_eval``
    then sees the first ``n_eval`` rows of the same draw (re-standardised), and the worlds are identical."""
    config.validate()
    ds = generate(config.scm_config(), seed)
    if config.n_eval is not None:
        ds = _prefix(ds, int(config.n_eval))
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


def second_measurement(config: ProxyDataConfig, seed: int = 0) -> np.ndarray:
    """A second measurement X' of the rows of ``make_dataset(config, seed)``: same H, u and mechanisms, fresh
    innovations, on the scale of the first measurement. Given H and u, X' is independent of any proxy computed from
    the first measurement, so conditioning tests of X' on it removes the residual coupling and nothing else."""
    config.validate()
    ds = generate(config.scm_config(), seed, second_view=True)
    n = config.n_used
    X, X2 = ds.df[ds.observed_names].to_numpy(float)[:n], ds.X_second[:n]
    if n < len(ds.df):
        sd = X.std(0)
        X2 = (X2 - X.mean(0)) / np.where(sd > 0, sd, 1.0)
    return X2


def reference_rows(config: ProxyDataConfig, seed: int = 0):
    """Rows of the world beyond the ``n_eval`` prefix, ``(X_ref, H_ref)``, on the scale of ``make_dataset``: they
    estimate population quantities (e.g. the exact linear posterior) without touching the evaluation rows."""
    n = config.n_used
    if n >= config.n_samples:
        raise ValueError("no rows beyond n_eval: set n_samples > n_eval")
    ds = generate(config.scm_config(), seed)
    X, H = ds.df[ds.observed_names].to_numpy(float), ds.H
    f = lambda A: ((A - A[:n].mean(0)) / A[:n].std(0))[n:]
    return f(X), f(H)


def expand_data_grid(grid: dict, fixed: Optional[dict] = None, seeds=(0,)) -> List[tuple]:
    """Cartesian product of ``grid`` (dict of lists) on top of ``fixed`` -> list of ``(config, seed)``.

    Invalid combinations (e.g. more children per confounder than observed variables) are dropped."""
    import itertools
    fixed = dict(fixed or {})
    keys = list(grid)
    out = []
    for values in itertools.product(*[grid[k] if isinstance(grid[k], list) else [grid[k]] for k in keys]):
        cfg = replace(ProxyDataConfig(), **{**fixed, **dict(zip(keys, values))})   # grid values override fixed
        if not cfg.is_valid():
            continue
        out += [(cfg, int(s)) for s in seeds]
    return out
