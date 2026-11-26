"""
Structure learners for the proxy study. All return a :class:`LearnerResult` whose ``adj`` is the
graph over the observed variables X only (package convention: ``adj[i, j] = 1, adj[j, i] = 0`` is
``i -> j``; both 1 is undirected or, for FCI, any non-directed mark).

``pc_always``  *(this study's default)* stable PC over X in which **every** CI test also conditions
               on the proxy block ẑ (pair-specific for leave-pair-out encoders). Orientation uses
               the X-X separating sets (v-structures + Meek rules 1-3). Footprint edges ẑ_l -> X_j
               are tested separately (ẑ_l vs X_j given the other latents and subsets of X_j's
               neighbours). Supports every CI test of :mod:`cei_ivae.proxy.citests` and ``u`` as an
               always-conditioned context block.
``pc_nodes``   the current team pipeline: causal-learn PC on [ẑ, X] with tiers (ẑ before X). The
               latents are ordinary nodes, so they are conditioned on only when PC picks them.
               Needs a pair-independent proxy. CI tests: ``fisherz``, ``kci``.
``fci_nodes``  causal-learn FCI on [ẑ, X] with the same tiers. Skeleton scored; ``n_bidirected``
               counts X <-> X edges (residual confounding flagged rather than turned into edges).
``ges_nodes``  causal-learn GES (BIC) on [ẑ, X], no tiers. Slow beyond ~30 nodes.

With ``kind: none`` the proxy block is empty, so ``pc_always`` and ``pc_nodes`` are naive PC on X
and ``fci_nodes`` is FCI on X.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .citests import CITester

LEARNERS = ("pc_always", "pc_nodes", "fci_nodes", "ges_nodes")
NODE_LEARNERS = ("pc_nodes", "fci_nodes", "ges_nodes")


@dataclass
class LearnerResult:
    adj: np.ndarray                                   # (d, d) graph over X
    footprints: Dict[int, List[int]] = field(default_factory=dict)   # j -> latent columns adjacent to X_j
    oriented: bool = True                              # False: only the skeleton is meaningful
    info: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------
# orientation
# ----------------------------------------------------------------------------
def orient(skel: np.ndarray, sepsets: Dict[tuple, tuple]) -> np.ndarray:
    """CPDAG from a skeleton and separating sets: v-structures, then Meek rules 1-3."""
    d = len(skel)
    A = skel.astype(int).copy()                       # undirected: A[i,j] = A[j,i] = 1

    def adjacent(a, b):
        return A[a, b] or A[b, a]

    def undirected(a, b):
        return A[a, b] and A[b, a]

    def directed(a, b):
        return A[a, b] and not A[b, a]

    for k in range(d):
        nb = [i for i in range(d) if skel[i, k]]
        for i, j in itertools.combinations(nb, 2):
            if skel[i, j]:
                continue
            S = sepsets.get((min(i, j), max(i, j)), ())
            if k in S:
                continue
            if not directed(k, i) and not directed(k, j):   # skip conflicting orientations
                A[k, i] = 0
                A[k, j] = 0
    changed = True
    while changed:
        changed = False
        for a, b in itertools.permutations(range(d), 2):
            if not undirected(a, b):
                continue
            # R1: c -> a - b, c and b non-adjacent  =>  a -> b
            r1 = any(directed(c, a) and not adjacent(c, b) for c in range(d) if c not in (a, b))
            # R2: a -> c -> b and a - b  =>  a -> b
            r2 = any(directed(a, c) and directed(c, b) for c in range(d) if c not in (a, b))
            # R3: a - c -> b, a - e -> b, c and e non-adjacent  =>  a -> b
            cs = [c for c in range(d) if c not in (a, b) and undirected(a, c) and directed(c, b)]
            r3 = any(not adjacent(c, e) for c, e in itertools.combinations(cs, 2))
            if r1 or r2 or r3:
                A[b, a] = 0
                changed = True
    return A


# ----------------------------------------------------------------------------
# PC with an always-conditioned (possibly pair-specific) latent block
# ----------------------------------------------------------------------------
def pc_always(tester: CITester, alpha: float = 0.01, max_k: Optional[int] = 3, footprints: bool = True,
              orient_edges: bool = True) -> LearnerResult:
    """Stable PC skeleton over X where each test conditions on ``S`` plus the proxy block."""
    t0 = time.time()
    d = tester.d
    adj = ~np.eye(d, dtype=bool)
    sepsets: Dict[tuple, tuple] = {}
    level = 0
    while True:
        snap = adj.copy()
        any_test = False
        for i, j in itertools.combinations(range(d), 2):
            if not adj[i, j]:
                continue
            for a, b in ((i, j), (j, i)):
                if not adj[i, j]:
                    break
                nb = [c for c in np.flatnonzero(snap[a]) if c != b]
                if len(nb) < level:
                    continue
                any_test = True
                for S in itertools.combinations(nb, level):
                    if tester.test_pair(i, j, S) > alpha:
                        adj[i, j] = adj[j, i] = False
                        sepsets[(i, j)] = tuple(S)
                        break
        level += 1
        if not any_test or (max_k is not None and level > max_k):
            break
    skel = adj.astype(int)
    A = orient(skel, sepsets) if orient_edges else skel
    fp: Dict[int, List[int]] = {}
    if footprints and tester.k > 0:
        for j in range(d):
            nb = list(np.flatnonzero(skel[j]))
            keep = []
            for l in range(tester.k):
                separated = False
                for lev in range(0, min(len(nb), max_k if max_k is not None else len(nb)) + 1):
                    for S in itertools.combinations(nb, lev):
                        if tester.test_latent(l, j, S) > alpha:
                            separated = True
                            break
                    if separated:
                        break
                if not separated:
                    keep.append(l)
            fp[j] = keep
    return LearnerResult(adj=A, footprints=fp, oriented=orient_edges,
                         info=dict(n_tests=tester.n_tests, seconds=round(time.time() - t0, 3)))


# ----------------------------------------------------------------------------
# causal-learn learners on [ẑ, X]
# ----------------------------------------------------------------------------
def _names(k: int, d: int):
    return [f"z{i + 1}" for i in range(k)], [f"X{j + 1}" for j in range(d)]


def _bk(zn, xn):
    from causallearn.graph.GraphNode import GraphNode
    from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
    bk = BackgroundKnowledge()
    for t, tier in enumerate((zn, xn)):
        for name in tier:
            bk.add_node_to_tier(GraphNode(name), t)
    return bk


def nodes_learner(name: str, X: np.ndarray, Z: np.ndarray, ci_test: str = "fisherz", alpha: float = 0.01,
                  max_k: Optional[int] = 3, use_tiers: bool = True) -> LearnerResult:
    """``pc_nodes`` | ``fci_nodes`` | ``ges_nodes`` on the matrix [Z, X]."""
    from ..causal.pc import causallearn_to_adj, run_pc
    t0 = time.time()
    k, d = Z.shape[1], X.shape[1]
    zn, xn = _names(k, d)
    data = np.column_stack([Z, X]) if k else X
    names = zn + xn
    info: dict = {}
    oriented = True
    if name == "pc_nodes":
        g = run_pc(data, names, alpha=alpha, indep_test=ci_test, tiers=[zn, xn] if (use_tiers and k) else None,
                   max_k=max_k)
        full = g.adj
    elif name == "fci_nodes":
        from causallearn.search.ConstraintBased.FCI import fci
        with contextlib.redirect_stdout(io.StringIO()):
            G, _ = fci(data, ci_test, float(alpha), depth=-1 if max_k is None else int(max_k), verbose=False,
                       show_progress=False, node_names=names, background_knowledge=_bk(zn, xn) if (use_tiers and k) else None)
        E = G.graph
        full = ((E != 0) | (E.T != 0)).astype(int)
        xx = E[k:, k:]
        info["n_bidirected"] = int(((xx == 1) & (xx.T == 1)).sum() // 2)
        oriented = False
    elif name == "ges_nodes":
        from causallearn.search.ScoreBased.GES import ges
        with contextlib.redirect_stdout(io.StringIO()):
            rec = ges(data, score_func="local_score_BIC", node_names=names)
        full = causallearn_to_adj(rec["G"].graph)
    else:
        raise ValueError(name)
    adj = full[k:, k:]
    fp = {j: [l for l in range(k) if full[l, k + j] or full[k + j, l]] for j in range(d)} if k else {}
    info["seconds"] = round(time.time() - t0, 3)
    return LearnerResult(adj=adj, footprints=fp, oriented=oriented, info=info)
