"""
Generic synthetic SCMs with masked nodes and environments, for the failure-mode study of
iVAE-based causal discovery.

One dataset is drawn in five steps (all from one seeded generator):

1. **Graph.** A random DAG (Erdos-Renyi or scale-free) over all nodes.
   * ``masking="confounder"``: the DAG is drawn over the ``n_observed`` nodes, and ``n_hidden``
     extra root nodes are added, each with ``hidden_children`` observed children
     (the textbook hidden-confounder setting, where iVAE's assumptions can hold).
   * otherwise: the DAG is drawn over ``n_observed + n_hidden`` nodes and ``n_hidden`` of them are
     masked by :func:`cei_ivae.synthetic.graphs.choose_hidden` (``random``, ``source``,
     ``mediator``, ``hub``). Hidden nodes can then have parents, be mediators or be leaves.
2. **Environments.** Each sample gets an environment ``e`` in ``{0..n_envs-1}``. The exogenous
   noise of the *target* nodes (``env_target``: hidden / observed / all / none) has an
   environment-specific mean and variance (``env_strength``). With ``env_target="hidden"`` and
   hidden roots, this is exactly iVAE's conditionally factorial prior p(z|u).
   ``env_modulation`` chooses what the environment shifts: ``both`` (mean and variance, the
   default), ``variance`` only, ``mean`` only, or ``degenerate`` (a large mean shift with almost
   no within-environment variance, so the targets are nearly a function of the environment).
3. **Mechanisms.** Nodes are generated in topological order,
   ``x_j = sqrt(1 - nu) * f_j(pa_j) / s_j + sqrt(nu) * eps_j``  (additive-noise mechanisms), with
   ``nu = noise_frac`` the share of noise variance and ``s_j`` the standard deviation of ``f_j``
   at ``hidden_strength = 1``. Inputs coming from hidden parents are multiplied by
   ``hidden_strength`` *before* ``f_j``, so the confounding share of the variance grows with it.
   ``f_j`` is ``linear``, ``additive`` (sum of random smooth 1-d functions), ``mlp`` (random
   one-hidden-layer network of all parents), ``nonadditive`` (network of parents *and* noise) or
   ``pnl`` (post-nonlinear: an invertible g applied to mlp + noise). ``heteroscedastic`` makes the
   noise scale depend on the parents. Noise: gaussian / laplace / student3 / uniform.
4. **Standardisation.** Every node is centred and scaled to unit variance after it is generated
   (``standardize=True``), so that variance does not grow along the causal order.
5. **Output.** Observed table (``sample_id``, ``X01..Xp``, ``env``, ``env_coarse``, ``batch``) and
   the ground truth: full DAG, hidden indices and values, latent projection (ADMG), MAG skeleton.

``env`` is the true environment label, ``env_coarse`` merges environments into two groups
(partly informative), ``batch`` is an independent random label (uninformative control).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from .graphs import (GRAPH_TYPES, MASKINGS, choose_hidden, latent_projection, mag_skeleton, random_dag,
                     topological_order)

MECHANISMS = ("linear", "additive", "mlp", "nonadditive", "pnl")
NOISES = ("gaussian", "laplace", "student3", "uniform")
ENV_TARGETS = ("hidden", "observed", "all", "none")
ENV_MODULATIONS = ("both", "variance", "mean", "degenerate")
ENV_STRENGTHS = {  # name -> (log-variance range of the noise scale^2, max |mean shift|)
    "none": ((1.0, 1.0), 0.0),
    "weak": ((0.7, 1.4), 0.0),
    "medium": ((0.2, 5.0), 1.0),
    "strong": ((0.02, 20.0), 2.0),
}


@dataclass
class SCMConfig:
    """All knobs of the generator (defaults = the baseline regime of the study)."""

    n_samples: int = 3000
    n_observed: int = 15
    n_hidden: int = 3
    masking: str = "confounder"
    hidden_children: int = 4           # masking="confounder" only
    graph: str = "er"
    expected_degree: float = 2.0
    mechanism: str = "linear"
    noise: str = "gaussian"
    noise_frac: float = 0.5
    heteroscedastic: bool = False
    hidden_strength: float = 1.0
    weight_range: tuple = (0.5, 2.0)   # |w| for linear mechanisms
    n_envs: int = 10
    env_strength: str = "medium"
    env_target: str = "hidden"
    env_modulation: str = "both"
    standardize: bool = True

    def validate(self) -> None:
        assert self.masking in MASKINGS, self.masking
        assert self.graph in GRAPH_TYPES, self.graph
        assert self.mechanism in MECHANISMS, self.mechanism
        assert self.noise in NOISES, self.noise
        assert self.env_target in ENV_TARGETS, self.env_target
        assert self.env_strength in ENV_STRENGTHS, self.env_strength
        assert self.env_modulation in ENV_MODULATIONS, self.env_modulation
        assert 0 < self.noise_frac < 1, "noise_frac must be in (0, 1)"
        assert self.n_hidden >= 0 and self.n_observed >= 2

    def to_dict(self) -> dict:
        d = asdict(self)
        d["weight_range"] = list(self.weight_range)
        return d


@dataclass
class SyntheticDataset:
    """Output of :func:`generate`. ``df`` is all the pipeline sees."""

    df: pd.DataFrame
    observed_names: List[str]
    hidden_names: List[str]
    A: np.ndarray                    # full DAG over all nodes (observed first, then hidden)
    hidden_idx: np.ndarray           # indices of hidden nodes in A
    H: np.ndarray                    # (n, n_hidden) values of the hidden nodes
    env: np.ndarray                  # (n,) environment index
    D: np.ndarray                    # latent projection, directed part (observed x observed)
    B: np.ndarray                    # latent projection, bidirected part (symmetric)
    mag: np.ndarray                  # MAG skeleton over observed nodes (symmetric)
    config: SCMConfig
    params: dict = field(default_factory=dict)
    X_second: Optional[np.ndarray] = None   # (n, observed) second measurement, see ``generate(second_view=True)``

    @property
    def dag_observed(self) -> np.ndarray:
        obs = [i for i in range(len(self.A)) if i not in set(self.hidden_idx)]
        return self.A[np.ix_(obs, obs)]

    def save(self, directory: str | Path, name: str) -> Path:
        """Write ``<name>.csv`` and ``truth/<name>_truth.npz``; returns the CSV path."""
        directory = Path(directory)
        (directory / "truth").mkdir(parents=True, exist_ok=True)
        csv = directory / f"{name}.csv"
        self.df.to_csv(csv, index=False)
        np.savez_compressed(
            directory / "truth" / f"{name}_truth.npz",
            A=self.A, hidden_idx=self.hidden_idx, H=self.H, env=self.env, D=self.D, B=self.B, mag=self.mag,
            observed_names=np.array(self.observed_names), hidden_names=np.array(self.hidden_names),
            config=np.array(json.dumps(self.config.to_dict())), params=np.array(json.dumps(self.params)),
        )
        return csv


# ----------------------------------------------------------------------------
# mechanisms
# ----------------------------------------------------------------------------
def _noise(kind: str, size, rng: np.random.Generator) -> np.ndarray:
    if kind == "gaussian":
        return rng.standard_normal(size)
    if kind == "laplace":
        return rng.laplace(0, 1 / np.sqrt(2), size)
    if kind == "student3":
        return rng.standard_t(3, size) / np.sqrt(3.0)
    if kind == "uniform":
        return rng.uniform(-np.sqrt(3), np.sqrt(3), size)
    raise ValueError(kind)


class _Mechanism:
    """A random parent function f_j, drawn once per node. ``__call__(V)`` with V (n, |pa|)."""

    def __init__(self, kind: str, n_par: int, rng: np.random.Generator, weight_range=(0.5, 2.0), width: int = 16):
        self.kind, self.n_par = kind, n_par
        if kind == "linear":
            self.w = rng.uniform(*weight_range, n_par) * rng.choice([-1, 1], n_par)
        elif kind == "additive":        # sum of random smooth 1-d functions (random Fourier features)
            M = 20
            self.freq = rng.normal(0, 1.5, (n_par, M))
            self.phase = rng.uniform(0, 2 * np.pi, (n_par, M))
            self.amp = rng.normal(0, 1, (n_par, M)) / np.sqrt(M)
        elif kind in ("mlp", "pnl"):
            self.W1 = rng.normal(0, 1, (n_par, width)) * 1.5 / np.sqrt(max(n_par, 1))
            self.b1 = rng.normal(0, 0.5, width)
            self.W2 = rng.normal(0, 1, width) / np.sqrt(width)
        elif kind == "nonadditive":
            self.W1 = rng.normal(0, 1, (n_par + 1, width)) * 1.5 / np.sqrt(n_par + 1)
            self.b1 = rng.normal(0, 0.5, width)
            self.W2 = rng.normal(0, 1, width) / np.sqrt(width)
        else:
            raise ValueError(kind)

    def __call__(self, V: np.ndarray, eps: Optional[np.ndarray] = None) -> np.ndarray:
        if self.kind == "linear":
            return V @ self.w
        if self.kind == "additive":
            out = np.zeros(len(V))
            for i in range(self.n_par):
                out += (self.amp[i] * np.cos(V[:, [i]] * self.freq[i] + self.phase[i])).sum(1)
            return out
        if self.kind in ("mlp", "pnl"):
            return np.tanh(V @ self.W1 + self.b1) @ self.W2
        # nonadditive: noise is an input of the network
        return np.tanh(np.column_stack([V, eps]) @ self.W1 + self.b1) @ self.W2


def _pnl_g(z: np.ndarray) -> np.ndarray:
    """Invertible post-nonlinearity (strictly increasing, non-linear in both tails)."""
    return np.sign(z) * np.abs(z) ** 1.5 + 0.5 * np.tanh(z)


def _std(v: np.ndarray) -> np.ndarray:
    s = v.std()
    return (v - v.mean()) / s if s > 1e-12 else v - v.mean()


# ----------------------------------------------------------------------------
# generator
# ----------------------------------------------------------------------------
def generate(config: SCMConfig, seed: int = 0, second_view: bool = False) -> SyntheticDataset:
    """Draw one dataset from the SCM described by ``config``.

    ``second_view`` also draws ``X_second``: the same rows measured again, with the same H, environments, mechanisms
    and scaling constants but **fresh innovations** for every observed variable. It uses its own random stream, so the
    first measurement is identical with and without it."""
    c = config
    c.validate()
    rng = np.random.default_rng(seed)
    p, K = c.n_observed, c.n_hidden

    # 1. graph -----------------------------------------------------------------
    if c.masking == "confounder":
        A_obs = random_dag(p, c.expected_degree, c.graph, rng)
        A = np.zeros((p + K, p + K), dtype=int)
        A[:p, :p] = A_obs
        for k in range(K):
            A[p + k, rng.choice(p, min(c.hidden_children, p), replace=False)] = 1
        hidden = np.arange(p, p + K)
    else:
        A_all = random_dag(p + K, c.expected_degree, c.graph, rng)
        hid = choose_hidden(A_all, K, c.masking, rng)
        obs = np.array([i for i in range(p + K) if i not in set(hid)], dtype=int)
        perm = np.concatenate([obs, hid])           # observed first, hidden last
        A = A_all[np.ix_(perm, perm)]
        hidden = np.arange(p, p + K)
    d = p + K
    is_hidden = np.zeros(d, bool)
    is_hidden[hidden] = True

    # 2. environments ------------------------------------------------------------
    env = rng.integers(0, c.n_envs, c.n_samples)
    (vlo, vhi), mshift = ENV_STRENGTHS[c.env_strength]
    target = {"hidden": is_hidden, "observed": ~is_hidden, "all": np.ones(d, bool),
              "none": np.zeros(d, bool)}[c.env_target]
    log_var = np.where(target[None, :], rng.uniform(np.log(vlo), np.log(vhi), (c.n_envs, d)), 0.0)
    means = np.where(target[None, :], rng.uniform(-mshift, mshift, (c.n_envs, d)), 0.0)
    if c.env_modulation == "variance":
        means = np.zeros_like(means)
    elif c.env_modulation == "mean":
        log_var = np.zeros_like(log_var)
    elif c.env_modulation == "degenerate":     # targets ~ function of the environment
        means = np.where(target[None, :], rng.normal(0, 1, (c.n_envs, d)), 0.0)
        log_var = np.where(target[None, :], np.full((c.n_envs, d), np.log(0.01)), 0.0)

    # 3-4. mechanisms, in topological order ------------------------------------------
    X = np.zeros((c.n_samples, d))
    mechs, scale = {}, {}
    order = topological_order(A)
    for j in order:
        eps = _noise(c.noise, c.n_samples, rng)
        eps = means[env, j] + np.sqrt(np.exp(log_var[env, j])) * eps
        eps0 = (eps.mean(), eps.std())
        f_scale = f_mean = None
        pa = np.flatnonzero(A[:, j])
        if len(pa) == 0:
            x = eps
        else:
            mech = _Mechanism(c.mechanism, len(pa), rng, c.weight_range)
            mechs[int(j)] = mech
            V = X[:, pa]
            gamma = np.where(is_hidden[pa], c.hidden_strength, 1.0)
            if c.mechanism == "nonadditive":
                e_in = np.sqrt(c.noise_frac / (1 - c.noise_frac)) * _std(eps)
                f1 = mech(V, e_in)
                x = mech(V * gamma, e_in) / (f1.std() + 1e-12)
            else:
                f1 = mech(V)                                   # scale reference at strength 1
                f_scale = f1.std() + 1e-12
                f = mech(V * gamma) / f_scale
                f_mean = f.mean()
                e = _std(eps)
                if c.heteroscedastic:
                    e = e * np.exp(0.75 * np.tanh(_std(f1)))
                    e = e / e.std()
                x = np.sqrt(1 - c.noise_frac) * (f - f.mean()) + np.sqrt(c.noise_frac) * e
                if c.mechanism == "pnl":
                    x = _pnl_g(_std(x))
        X[:, j] = _std(x) if c.standardize else x
        scale[int(j)] = (eps0, f_scale, f_mean, x.mean(), x.std())

    X2 = None
    if second_view:
        if c.mechanism == "nonadditive" or c.heteroscedastic:
            raise NotImplementedError("second_view: additive homoscedastic noise only")
        rng2 = np.random.default_rng([seed, 4242])
        X2 = X.copy()
        for j in order:
            if is_hidden[j]:
                continue                                       # H is the same in both measurements
            eps0, f_scale, f_mean, mx, sx = scale[int(j)]
            eps = means[env, j] + np.sqrt(np.exp(log_var[env, j])) * _noise(c.noise, c.n_samples, rng2)
            pa = np.flatnonzero(A[:, j])
            if len(pa) == 0:
                x = eps
            else:
                gamma = np.where(is_hidden[pa], c.hidden_strength, 1.0)
                f = mechs[int(j)](X2[:, pa] * gamma) / f_scale
                x = np.sqrt(1 - c.noise_frac) * (f - f_mean) + np.sqrt(c.noise_frac) * (eps - eps0[0]) / eps0[1]
                if c.mechanism == "pnl":
                    raise NotImplementedError("second_view: pnl")
            X2[:, j] = (x - mx) / sx if c.standardize else x

    # 5. output ----------------------------------------------------------------------
    obs_idx = np.arange(p)
    obs_names = [f"X{i + 1:02d}" for i in range(p)]
    hid_names = [f"H{k + 1}" for k in range(K)]
    df = pd.DataFrame(X[:, obs_idx], columns=obs_names)
    df.insert(0, "sample_id", [f"S{i:05d}" for i in range(c.n_samples)])
    df["env"] = [f"e{e:02d}" for e in env]
    df["env_coarse"] = [f"g{e % 2}" for e in env]
    df["batch"] = [f"b{b:02d}" for b in rng.integers(0, c.n_envs, c.n_samples)]

    _, D, B = latent_projection(A, hidden)
    mag = mag_skeleton(A, hidden) if K > 0 else ((A[:p, :p] + A[:p, :p].T) > 0).astype(int)
    params = dict(seed=seed, env_log_var=log_var.round(4).tolist(), env_means=means.round(4).tolist(),
                  hidden_has_parents=[bool(A[:, h].any()) for h in hidden],
                  hidden_n_children=[int(A[h].sum()) for h in hidden])
    return SyntheticDataset(df=df, observed_names=obs_names, hidden_names=hid_names, A=A, hidden_idx=hidden,
                            H=X[:, hidden], env=env, D=D, B=B, mag=mag, config=c, params=params,
                            X_second=None if X2 is None else X2[:, obs_idx])


def describe(ds: SyntheticDataset) -> dict:
    """Structural descriptors of a dataset (recorded in the corpus design table)."""
    p = len(ds.observed_names)
    iu = np.triu_indices(p, 1)
    dag_skel = ((ds.dag_observed + ds.dag_observed.T) > 0)[iu]
    proj_skel = ((ds.D + ds.D.T) > 0)[iu]
    conf = (ds.B > 0)[iu]
    X = ds.df[ds.observed_names].to_numpy()
    if ds.H.shape[1]:
        Xc = np.column_stack([X, np.ones(len(X))])
        res = ds.H - Xc @ np.linalg.lstsq(Xc, ds.H, rcond=None)[0]
        r2 = 1 - res.var(0) / ds.H.var(0)
    else:
        r2 = np.array([np.nan])
    return dict(
        r2_h_given_x=float(np.mean(r2)), r2_h_given_x_min=float(np.min(r2)),  # linear recoverability of H
        n_dag_edges=int(dag_skel.sum()), n_proj_edges=int(proj_skel.sum()),
        n_mediated_edges=int((proj_skel & ~dag_skel).sum()),          # created by hidden mediators
        n_bidirected=int(conf.sum()), n_confounded_only=int((conf & ~proj_skel).sum()),
        n_mag_edges=int(ds.mag[iu].sum()),
        frac_hidden_with_parents=float(np.mean(ds.params["hidden_has_parents"])) if ds.H.shape[1] else 0.0,
        mean_hidden_children=float(np.mean(ds.params["hidden_n_children"])) if ds.H.shape[1] else 0.0,
    )
