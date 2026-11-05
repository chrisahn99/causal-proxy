"""
Step 3 of the pipeline: **decoding** -- map latent factors back to microbes.

The iVAE decoder ``f: z -> x`` tells us which observed features each latent
factor drives. We summarise it by the *loading matrix*::

    L[j, i] = E_x | d f_j / d z_i |          (feature j, latent i)

computed by automatic differentiation at the posterior means of the data.
(For a linear decoder this is just |weights|.)

Uses:

* **interpretation**: "latent 2 mostly acts on taxa 3, 5 and 8" -> candidate
  footprint of a hidden confounder;
* **latent-mode causal discovery**: an edge ``z_a -> z_b`` found among latents
  is mapped to edges between the feature modules of ``z_a`` and ``z_b``.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from ..models import IVAE
from .pc import CausalGraph


def latent_loadings(model: IVAE, Z: np.ndarray, feature_names: List[str], latent_names: List[str],
                    normalize: bool = True, max_samples: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Mean absolute decoder Jacobian, as a (features x latents) DataFrame.

    Parameters
    ----------
    model : IVAE
    Z : ndarray (n_samples, latent_dim)
        Latent codes at which the Jacobian is evaluated (usually the encoded data).
    normalize : bool
        Divide each column by its max so that loadings are in [0, 1] per latent.
    max_samples : int
        Sub-sample Z for speed.
    """
    rng = np.random.default_rng(seed)
    if len(Z) > max_samples:
        Z = Z[rng.choice(len(Z), max_samples, replace=False)]
    J = model.decoder_jacobian(torch.as_tensor(Z, dtype=torch.float32))  # (B, d_x, d_z)
    L = J.abs().mean(0).numpy()
    if normalize:
        L = L / np.maximum(L.max(axis=0, keepdims=True), 1e-12)
    return pd.DataFrame(L, index=feature_names, columns=latent_names)


def latent_footprints(loadings: pd.DataFrame, threshold: float = 0.5) -> Dict[str, List[str]]:
    """Features whose (normalised) loading on each latent is >= ``threshold``."""
    return {z: loadings.index[loadings[z] >= threshold].tolist() for z in loadings.columns}


def map_latent_graph_to_features(latent_graph: CausalGraph, footprints: Dict[str, List[str]],
                                 feature_names: List[str]) -> CausalGraph:
    """Turn latent-level edges into feature-level edges using the footprints.

    ``z_a -> z_b`` becomes ``x_j -> x_k`` for every ``x_j`` in footprint(z_a) and
    ``x_k`` in footprint(z_b) (undirected stays undirected). This is a deliberately
    simple rule -- a natural place for research improvements.
    """
    n = len(feature_names)
    pos = {f: i for i, f in enumerate(feature_names)}
    A = np.zeros((n, n), dtype=int)
    names = latent_graph.names
    for a, b, kind in latent_graph.edges():
        for xa in footprints.get(a, []):
            for xb in footprints.get(b, []):
                if xa == xb:
                    continue
                A[pos[xa], pos[xb]] = 1
                if kind == "--":
                    A[pos[xb], pos[xa]] = 1
    return CausalGraph(A, list(feature_names), info=dict(latent_graph.info, mapped_from=names))
