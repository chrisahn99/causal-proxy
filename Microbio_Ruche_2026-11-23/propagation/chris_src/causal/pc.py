"""
Thin, documented wrapper around the PC algorithm of ``causal-learn``.

PC (Spirtes, Glymour & Scheines) starts from a complete graph, removes the edge
``a -- b`` as soon as it finds a set S with ``a ⫫ b | S`` (conditional
independence test at level ``alpha``), then orients v-structures and propagates
orientations (Meek rules). The output is a CPDAG: some edges stay undirected
because data alone cannot orient them (slide 24).

Here we only expose what we need and convert causal-learn's output to the
package-wide adjacency convention (see :mod:`cei_ivae.metrics`).

Swapping PC for GES / LOAD later only requires another function with the same
signature returning a :class:`CausalGraph`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence

import numpy as np

from ..metrics import edge_list


@dataclass
class CausalGraph:
    """A causal graph over named nodes (CPDAG adjacency convention).

    Attributes
    ----------
    adj : ndarray (n, n)
        ``adj[i, j] = 1, adj[j, i] = 0`` means ``i -> j``; both 1 means ``i -- j``.
    names : list of str
    info : dict
        Algorithm, parameters, runtime...
    raw : Any
        The raw causal-learn object (``CausalGraph``), for advanced use.
    """

    adj: np.ndarray
    names: List[str]
    info: dict = field(default_factory=dict)
    raw: Any = None

    def edges(self):
        """List of ``(a, b, "->" | "--")``."""
        return edge_list(self.adj, self.names)

    def subgraph(self, keep: Sequence[str]) -> "CausalGraph":
        """Restrict to a subset of nodes (e.g. only the microbes)."""
        idx = [self.names.index(k) for k in keep]
        return CausalGraph(self.adj[np.ix_(idx, idx)].copy(), list(keep), dict(self.info))

    def to_frame(self):
        """Edge list as a DataFrame with columns ``source, target, type``."""
        import pandas as pd
        return pd.DataFrame(self.edges(), columns=["source", "target", "type"])

    def __repr__(self) -> str:
        e = self.edges()
        return f"CausalGraph({len(self.names)} nodes, {len(e)} edges: " + ", ".join(f"{a}{k}{b}" for a, b, k in e[:8]) + (" ..." if len(e) > 8 else "") + ")"


def causallearn_to_adj(G: np.ndarray) -> np.ndarray:
    """Convert causal-learn's endpoint matrix to our adjacency convention.

    causal-learn: ``G[i,j] = -1, G[j,i] = 1``  ->  ``i -> j``;
    ``G[i,j] = G[j,i] = -1`` -> ``i -- j``; ``G[i,j] = G[j,i] = 1`` -> ``i <-> j``
    (rare for PC; treated here as undirected).
    """
    n = G.shape[0]
    A = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if G[i, j] == -1 and G[j, i] == 1:
                A[i, j] = 1
            elif G[i, j] != 0 and G[j, i] != 0 and not (G[i, j] == 1 and G[j, i] == -1):
                A[i, j] = A[j, i] = 1
    return A


def run_pc(
    data: np.ndarray,
    names: List[str],
    alpha: float = 0.01,
    indep_test: str = "fisherz",
    tiers: Optional[List[List[str]]] = None,
    stable: bool = True,
    max_k: Optional[int] = None,
    show_progress: bool = False,
) -> CausalGraph:
    """Run PC on ``data`` (n_samples, n_nodes).

    Parameters
    ----------
    data : ndarray (n_samples, n_nodes)
    names : list of str
        Node names (one per column).
    alpha : float
        Significance level of the CI tests. Smaller = sparser graph.
    indep_test : str
        ``"fisherz"`` (partial correlation; linear-Gaussian, fast),
        ``"kci"`` (kernel CI test; nonlinear, slow -- subsample to < ~1000 rows),
        ``"rcit"`` / ``"fastkci"`` (faster nonlinear approximations), ...
        Any test name accepted by ``causallearn``.
    tiers : list of list of str, optional
        Temporal / causal tiers: a node in tier ``t`` can never cause a node in
        tier ``s < t``. E.g. ``[latents, microbes]`` forbids microbe -> latent.
    stable : bool
        Order-independent ("stable") skeleton search.
    max_k : int, optional
        Max size of conditioning sets (speeds up large graphs).

    Returns
    -------
    CausalGraph
    """
    import time

    from causallearn.graph.GraphNode import GraphNode
    from causallearn.search.ConstraintBased.PC import pc
    from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge

    bk = None
    if tiers:
        bk = BackgroundKnowledge()
        for t, tier in enumerate(tiers):
            for name in tier:
                bk.add_node_to_tier(GraphNode(name), t)

    kwargs = dict(alpha=alpha, indep_test=indep_test, stable=stable, background_knowledge=bk,
                  node_names=list(names), show_progress=show_progress, verbose=False)
    if max_k is not None:
        kwargs["max_k"] = max_k
    t0 = time.time()
    cg = pc(np.asarray(data, dtype=float), **kwargs)
    adj = causallearn_to_adj(cg.G.graph)
    info = dict(algorithm="pc", alpha=alpha, indep_test=indep_test, stable=stable, max_k=max_k,
                tiers=tiers, runtime_s=time.time() - t0)
    return CausalGraph(adj=adj, names=list(names), info=info, raw=cg)
