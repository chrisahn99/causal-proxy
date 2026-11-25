"""
Step 2 of the pipeline: causal discovery **using the iVAE latents**.

Three modes are implemented (``mode=...``):

``"observed"`` -- *naive baseline*
    PC on the microbes ``X`` only. Hidden confounders create spurious
    microbe-microbe edges (slide 31: the B -- C link produced by H).

``"augmented"`` -- *default*
    PC on ``[X, Ẑ]``: the iVAE latents are appended as extra nodes, standing in
    for the unmeasured confounders H. With tiered background knowledge
    (latents can cause microbes, never the reverse), conditioning on Ẑ blocks
    the back-door paths ``x_a <- H -> x_b`` and the spurious edges disappear.
    The microbe-microbe subgraph is the answer ("cleaned of the confounders'
    spurious links", slide 34); the latent -> microbe edges give the
    estimated footprint of each confounder.

``"latent"``
    PC on ``Ẑ`` only, then edges are mapped back to microbes via the decoder
    (:mod:`cei_ivae.causal.decoding`). **Caveat**: the iVAE prior makes the
    latents conditionally independent given u by construction, so this graph is
    expected to be (nearly) empty unless the model is extended (e.g. a causal
    / structured prior as in CausalVAE, CPTiVAE...). Kept as a starting point
    for those research directions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .pc import CausalGraph, run_pc

MODES = ("observed", "augmented", "latent")


@dataclass
class CausalConfig:
    """Parameters of the causal-discovery step.

    Attributes
    ----------
    modes : list of str
        Which of ``observed``, ``augmented``, ``latent`` to run.
    alpha : float
        CI-test significance level.
    indep_test : str
        ``fisherz`` | ``kci`` | ``rcit`` | ``fastkci`` | ... (see :func:`run_pc`).
    max_samples : int, optional
        Randomly sub-sample rows before PC (needed for kernel tests).
    use_tiers : bool
        In augmented mode, forbid microbe -> latent edges.
    max_k : int, optional
        Max conditioning-set size.
    footprint_threshold : float
        Loading threshold used to map latents to microbes (latent mode / reports).
    """

    modes: List[str] = field(default_factory=lambda: ["observed", "augmented"])
    alpha: float = 0.01
    indep_test: str = "fisherz"
    max_samples: Optional[int] = None
    use_tiers: bool = True
    max_k: Optional[int] = None
    footprint_threshold: float = 0.5
    seed: int = 0


@dataclass
class DiscoveryResult:
    """Output of :func:`discover`.

    Attributes
    ----------
    mode : str
    graph : CausalGraph
        Graph over all nodes PC was run on.
    feature_graph : CausalGraph
        Microbe-microbe graph (the object to compare with the truth).
    latent_children : dict
        Augmented mode: microbes adjacent to each latent (estimated confounder footprint).
    """

    mode: str
    graph: CausalGraph
    feature_graph: CausalGraph
    latent_children: Dict[str, List[str]] = field(default_factory=dict)


def _subsample(n: int, max_samples: Optional[int], seed: int) -> np.ndarray:
    if max_samples is None or n <= max_samples:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, max_samples, replace=False))


def discover(
    X: np.ndarray,
    feature_names: List[str],
    Z: Optional[np.ndarray] = None,
    latent_names: Optional[List[str]] = None,
    mode: str = "augmented",
    config: Optional[CausalConfig] = None,
    footprints: Optional[Dict[str, List[str]]] = None,
    context: Optional[np.ndarray] = None,
    context_names: Optional[List[str]] = None,
) -> DiscoveryResult:
    """Run one causal-discovery mode.

    Parameters
    ----------
    X : ndarray (n_samples, n_features)
        Pre-processed microbes (same matrix the iVAE was trained on).
    feature_names : list of str
    Z : ndarray (n_samples, latent_dim), optional
        iVAE latents (required for ``augmented`` and ``latent``). You can also
        pass the *true* hidden factors here to get an oracle upper bound.
    latent_names : list of str, optional
        Defaults to ``z1, z2, ...``.
    mode : {"observed", "augmented", "latent"}
    config : CausalConfig
    footprints : dict, optional
        Latent -> list of features; required for ``latent`` mode (see
        :func:`cei_ivae.causal.decoding.latent_footprints`).
    context : ndarray (n_samples, c), optional
        Context variables added as extra PC nodes in a first tier that nothing can cause (CD-NOD style),
        typically the auxiliary variable u as one segment-index column. iVAE latents are dependent through
        u; with u as a node, PC can explain that dependence instead of linking co-modulated variables.
        ``observed`` and ``augmented`` modes only. Default: no context node (unchanged behaviour).
    context_names : list of str, optional
        Defaults to ``u1, u2, ...``.
    """
    cfg = config or CausalConfig()
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    idx = _subsample(len(X), cfg.max_samples, cfg.seed)
    pc_kw = dict(alpha=cfg.alpha, indep_test=cfg.indep_test, max_k=cfg.max_k)
    if context is not None:
        if mode == "latent":
            raise ValueError("context nodes are not supported in latent mode")
        context = np.asarray(context, dtype=float).reshape(len(X), -1)
        context_names = list(context_names or [f"u{i + 1}" for i in range(context.shape[1])])
    else:
        context, context_names = np.zeros((len(X), 0)), []

    if mode == "observed":
        if not context_names:
            g = run_pc(X[idx], feature_names, **pc_kw)
            return DiscoveryResult(mode, g, g)
        names = context_names + list(feature_names)
        g = run_pc(np.hstack([context[idx], X[idx]]), names, tiers=[context_names, list(feature_names)], **pc_kw)
        return DiscoveryResult(mode, g, g.subgraph(feature_names))

    if Z is None:
        raise ValueError(f"mode '{mode}' needs latents Z")
    latent_names = latent_names or [f"z{i + 1}" for i in range(Z.shape[1])]

    if mode == "augmented":
        names = context_names + list(latent_names) + list(feature_names)
        if cfg.use_tiers:
            tiers = [list(latent_names), list(feature_names)]
        else:
            tiers = [list(latent_names) + list(feature_names)] if context_names else None
        if context_names:
            tiers = [context_names] + tiers
        g = run_pc(np.hstack([context[idx], Z[idx], X[idx]]), names, tiers=tiers, **pc_kw)
        c, k = len(context_names), len(latent_names)
        children = {z: [feature_names[j] for j in range(len(feature_names))
                        if g.adj[c + i, c + k + j] or g.adj[c + k + j, c + i]] for i, z in enumerate(latent_names)}
        return DiscoveryResult(mode, g, g.subgraph(feature_names), latent_children=children)

    # latent mode
    from .decoding import map_latent_graph_to_features
    if footprints is None:
        raise ValueError("latent mode needs `footprints` (see decoding.latent_footprints)")
    g = run_pc(Z[idx], list(latent_names), **pc_kw)
    return DiscoveryResult(mode, g, map_latent_graph_to_features(g, footprints, feature_names))
