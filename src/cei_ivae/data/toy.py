"""
Toy "gut microbiome" generator with a **known causal graph** and **hidden confounders**.

This mimics the situation of the project (slides 30-34):

* a handful of microbes (taxa) with true causal links between them
  (microbe A -> microbe B, ...),
* a few **hidden factors H** (immune state, transit time, past antibiotics, ...)
  that are *never recorded* but act on several microbes at once and therefore
  create **spurious** microbe-microbe correlations,
* **auxiliary variables u** (age, diet, sex) that are recorded. Some of them
  (age group x diet) *modulate the variance* of the hidden factors -- this is
  exactly the assumption the iVAE needs for identifiability. Others (sex) are
  *uninformative* and are included on purpose so that you can test "what if we
  pick the wrong auxiliary variable?".

Structural causal model (default ``mechanism="linear"``)::

    segment s = (age_group, diet)                    # e.g. 5 x 2 = 10 segments
    H_k | s   ~ N( mu_{s,k}, sigma^2_{s,k} )          # hidden, variance depends on s
    x_j       = sum_{i in pa(j)} w_ij * phi(x_i)      # true microbe -> microbe effects
              + sum_k  lam_kj * H_k                   # confounding
              + eps_j,      eps_j ~ N(0, noise_std^2)

with ``phi = identity`` (linear) or ``phi = tanh`` (``mechanism="nonlinear"``).

The generator returns everything needed to *evaluate* the pipeline: the true
hidden factors, the true microbe DAG and which microbes each hidden factor hits.

Example
-------
>>> toy = make_toy_microbiome(n_samples=4000, seed=0)
>>> toy.df.head()                      # what a real dataset would look like
>>> toy.adj_microbes                   # true DAG, adj[i, j] = 1 means i -> j
>>> toy.spurious_pairs()               # pairs only linked through a hidden factor
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class ToyDataset:
    """Container returned by :func:`make_toy_microbiome`.

    Attributes
    ----------
    df : pandas.DataFrame
        Observed table, one row per sample: ``sample_id``, the taxa columns,
        and the auxiliary columns (``age``, ``age_group``, ``diet``, ``sex``).
        **This is the only thing the pipeline sees.**
    feature_cols : list of str
        Names of the microbe (taxa) columns.
    aux_cols : list of str
        Names of all recorded metadata columns.
    hidden : numpy.ndarray, shape (n_samples, n_hidden)
        True values of the hidden confounders H (ground truth, never observed).
    adj_microbes : numpy.ndarray, shape (n_microbes, n_microbes)
        True DAG among microbes, ``adj[i, j] = 1`` iff ``i -> j``.
    adj_hidden : numpy.ndarray, shape (n_hidden, n_microbes)
        ``adj_hidden[k, j] = 1`` iff hidden factor ``H_k -> microbe j``.
    segment : numpy.ndarray, shape (n_samples,)
        Integer id of the (age_group, diet) segment of each sample.
    params : dict
        All generating parameters (weights, variances, ...), for reference.
    """

    df: pd.DataFrame
    feature_cols: List[str]
    aux_cols: List[str]
    hidden: np.ndarray
    adj_microbes: np.ndarray
    adj_hidden: np.ndarray
    segment: np.ndarray
    params: dict = field(default_factory=dict)

    @property
    def hidden_names(self) -> List[str]:
        return [f"H{k + 1}" for k in range(self.hidden.shape[1])]

    def spurious_pairs(self) -> List[Tuple[str, str]]:
        """Microbe pairs that share a hidden parent but are **not** adjacent in the true DAG.

        These are the links a naive causal discovery on the microbes alone is
        expected to (wrongly) report.
        """
        names = self.feature_cols
        skel = (self.adj_microbes + self.adj_microbes.T) > 0
        pairs = set()
        for k in range(self.adj_hidden.shape[0]):
            children = np.flatnonzero(self.adj_hidden[k])
            for a in children:
                for b in children:
                    if a < b and not skel[a, b]:
                        pairs.add((names[a], names[b]))
        return sorted(pairs)

    # -- persistence -------------------------------------------------------------
    def save(self, directory: str | Path, name: str = "toy_microbiome") -> Path:
        """Write ``<name>.csv`` (observed data) and ``<name>_ground_truth.npz`` (truth).

        Returns the path of the CSV file.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        csv_path = directory / f"{name}.csv"
        self.df.to_csv(csv_path, index=False)
        np.savez(
            directory / f"{name}_ground_truth.npz",
            hidden=self.hidden,
            adj_microbes=self.adj_microbes,
            adj_hidden=self.adj_hidden,
            segment=self.segment,
            feature_cols=np.array(self.feature_cols),
            aux_cols=np.array(self.aux_cols),
            params=np.array(json.dumps(self.params)),
        )
        return csv_path


@dataclass
class GroundTruth:
    """Ground truth loaded back from disk (see :func:`load_ground_truth`)."""

    hidden: np.ndarray
    adj_microbes: np.ndarray
    adj_hidden: np.ndarray
    feature_cols: List[str]
    segment: Optional[np.ndarray] = None


def load_ground_truth(path: str | Path) -> GroundTruth:
    """Load a ``*_ground_truth.npz`` written by :meth:`ToyDataset.save`."""
    f = np.load(path, allow_pickle=False)
    return GroundTruth(
        hidden=f["hidden"],
        adj_microbes=f["adj_microbes"],
        adj_hidden=f["adj_hidden"],
        feature_cols=[str(c) for c in f["feature_cols"]],
        segment=f["segment"] if "segment" in f else None,
    )


def _random_dag(n: int, expected_degree: float, rng: np.random.Generator) -> np.ndarray:
    """Erdos-Renyi DAG on ``n`` nodes in topological order 0..n-1."""
    p = min(1.0, expected_degree / max(n - 1, 1))
    adj = np.triu((rng.random((n, n)) < p).astype(int), k=1)
    return adj


def make_toy_microbiome(
    n_samples: int = 5000,
    n_microbes: int = 10,
    n_hidden: int = 3,
    hidden_children: int = 5,
    expected_degree: float = 1.0,
    n_age_groups: int = 5,
    diets: Tuple[str, ...] = ("omnivore", "vegetarian"),
    var_range: Tuple[float, float] = (0.1, 5.0),
    modulate_mean: bool = True,
    noise_std: float = 0.3,
    mechanism: str = "linear",
    seed: int = 0,
    hidden_strength: float = 1.0,
    hidden_mechanism: str = "linear",
    edge_weight_range: Tuple[float, float] = (0.5, 1.0),
    noise_dist: str = "gaussian",
    output: str = "continuous",
    seq_depth: int = 5000,
) -> ToyDataset:
    """Simulate a confounded microbiome-like dataset with known ground truth.

    Parameters
    ----------
    n_samples : int
        Number of individuals (rows).
    n_microbes : int
        Number of observed taxa (columns ``taxon_01`` ...).
    n_hidden : int
        Number of hidden confounders H.
    hidden_children : int
        Number of microbes each hidden factor acts on. Must be >= 2 to create
        spurious links.
    expected_degree : float
        Expected number of true causal neighbours per microbe.
    n_age_groups : int
        Number of age groups. Together with ``diets`` this defines the
        ``n_age_groups * len(diets)`` segments that modulate H.
    diets : tuple of str
        Diet categories.
    var_range : (float, float)
        Range (log-uniform) of the per-segment variances of the hidden factors.
        A wide range = an *informative* auxiliary variable.
    modulate_mean : bool
        If True, the per-segment mean of H also changes (mildly).
    noise_std : float
        Standard deviation of the microbe-specific noise eps.
    mechanism : {"linear", "nonlinear"}
        Linear-Gaussian SCM (Fisher-z tests are exact) or ``tanh`` parent effects.
    seed : int
        Random seed (everything is reproducible).
    hidden_strength : float
        Multiplies the confounding loadings ``lam_kj`` (default range 0.8-1.2).
        Small = weak confounding, large = confounding dominates the true links.
    hidden_mechanism : {"linear", "nonlinear"}
        How H enters the microbes: ``lam * H`` or ``lam * g(H)`` with
        ``g(h) = tanh(h) + 0.3 h^2`` (non-monotone, non-Gaussian footprint).
    edge_weight_range : (float, float)
        Range of |w_ij| for the true microbe -> microbe effects.
    noise_dist : {"gaussian", "laplace", "student3"}
        Distribution of eps (rescaled to standard deviation ``noise_std``).
    output : {"continuous", "compositional"}
        ``"compositional"`` turns the latent log-abundances ``X`` into
        multinomial read counts (``seq_depth`` reads per sample, softmax of X):
        the table then has zeros and a closure constraint, as real 16S data.
        The ground truth still refers to the latent log-abundances.
    seq_depth : int
        Reads per sample for ``output="compositional"``.

    Returns
    -------
    ToyDataset
    """
    if hidden_children > n_microbes:
        raise ValueError("hidden_children cannot exceed n_microbes")
    rng = np.random.default_rng(seed)

    # --- metadata / auxiliary variables ---------------------------------------
    n_diets = len(diets)
    n_seg = n_age_groups * n_diets
    age_group = rng.integers(0, n_age_groups, n_samples)
    diet = rng.integers(0, n_diets, n_samples)
    segment = age_group * n_diets + diet
    edges = np.linspace(1, 90, n_age_groups + 1)                       # age brackets
    age = rng.uniform(edges[age_group], edges[age_group + 1])
    sex = rng.choice(["F", "M"], n_samples)                             # uninformative on purpose

    # --- hidden confounders: variance (and mean) modulated by the segment -------
    log_var = rng.uniform(np.log(var_range[0]), np.log(var_range[1]), (n_seg, n_hidden))
    means = rng.uniform(-1, 1, (n_seg, n_hidden)) if modulate_mean else np.zeros((n_seg, n_hidden))
    H = means[segment] + np.sqrt(np.exp(log_var[segment])) * rng.standard_normal((n_samples, n_hidden))

    # --- causal structure ---------------------------------------------------------
    adj = _random_dag(n_microbes, expected_degree, rng)
    W = adj * rng.uniform(edge_weight_range[0], edge_weight_range[1], adj.shape) * rng.choice([-1, 1], adj.shape)
    adj_hidden = np.zeros((n_hidden, n_microbes), dtype=int)
    for k in range(n_hidden):
        adj_hidden[k, rng.choice(n_microbes, hidden_children, replace=False)] = 1
    Lam = adj_hidden * rng.uniform(0.8, 1.2, adj_hidden.shape) * rng.choice([-1, 1], adj_hidden.shape)
    Lam = Lam * hidden_strength

    phi = (lambda v: v) if mechanism == "linear" else np.tanh
    if mechanism not in ("linear", "nonlinear"):
        raise ValueError("mechanism must be 'linear' or 'nonlinear'")

    if hidden_mechanism == "linear":
        GH = H
    elif hidden_mechanism == "nonlinear":
        GH = np.tanh(H) + 0.3 * H ** 2
        GH = (GH - GH.mean(0)) / (GH.std(0) + 1e-12) * H.std(0)
    else:
        raise ValueError("hidden_mechanism must be 'linear' or 'nonlinear'")

    def _noise(size):
        if noise_dist == "gaussian":
            return rng.standard_normal(size)
        if noise_dist == "laplace":
            return rng.laplace(0, 1 / np.sqrt(2), size)
        if noise_dist == "student3":
            return rng.standard_t(3, size) / np.sqrt(3.0)
        raise ValueError("noise_dist must be gaussian | laplace | student3")

    X = np.zeros((n_samples, n_microbes))
    for j in range(n_microbes):  # topological order
        X[:, j] = phi(X) @ W[:, j] + GH @ Lam[:, j] + noise_std * _noise(n_samples)

    # --- assemble the observed table --------------------------------------------
    feature_cols = [f"taxon_{j + 1:02d}" for j in range(n_microbes)]
    if output == "compositional":
        logits = X - X.max(1, keepdims=True)
        prob = np.exp(logits)
        prob /= prob.sum(1, keepdims=True)
        table = np.stack([rng.multinomial(seq_depth, pr) for pr in prob]).astype(float)
    elif output == "continuous":
        table = X
    else:
        raise ValueError("output must be 'continuous' or 'compositional'")
    df = pd.DataFrame(table, columns=feature_cols)
    df.insert(0, "sample_id", [f"S{i:05d}" for i in range(n_samples)])
    df["age"] = np.round(age, 1)
    df["age_group"] = [f"age_{g + 1}" for g in age_group]
    df["diet"] = [diets[d] for d in diet]
    df["sex"] = sex

    params = dict(
        n_samples=n_samples, n_microbes=n_microbes, n_hidden=n_hidden, hidden_children=hidden_children,
        expected_degree=expected_degree, n_age_groups=n_age_groups, diets=list(diets),
        var_range=list(var_range), modulate_mean=modulate_mean, noise_std=noise_std, mechanism=mechanism,
        seed=seed, W=W.tolist(), Lambda=Lam.tolist(), hidden_log_var=log_var.tolist(),
        hidden_means=means.tolist(), hidden_strength=hidden_strength, hidden_mechanism=hidden_mechanism,
        edge_weight_range=list(edge_weight_range), noise_dist=noise_dist, output=output, seq_depth=seq_depth,
    )
    return ToyDataset(
        df=df, feature_cols=feature_cols, aux_cols=["age", "age_group", "diet", "sex"], hidden=H,
        adj_microbes=adj, adj_hidden=adj_hidden, segment=segment, params=params,
    )
