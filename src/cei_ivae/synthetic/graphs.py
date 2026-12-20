"""
Random DAGs, masking strategies and the graphs implied by hiding nodes.

Convention: ``A[i, j] = 1`` means ``i -> j``.

* :func:`random_dag` -- Erdos-Renyi or scale-free DAG in a random topological order.
* :func:`choose_hidden` -- which nodes of a DAG are masked (random, sources, mediators, hubs).
* :func:`hidden_reach` -- for every node, the nodes it reaches through paths whose
  intermediate nodes are all hidden.
* :func:`latent_projection` -- the ADMG over the observed nodes (directed part + bidirected part).
* :func:`mag_skeleton` -- adjacencies of the MAG / PAG over the observed nodes (what an
  algorithm that allows hidden variables, such as FCI, can recover at best).
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

GRAPH_TYPES = ("er", "sf", "tiered", "hub", "modular")
MASKINGS = ("confounder", "random", "source", "mediator", "hub")
WEIGHTED_FAMILIES = ("tiered", "hub", "modular")


def _weighted_family_dag(d: int, expected_degree: float, graph: str, rng: np.random.Generator) -> np.ndarray:
    """RQ3's structured graph families (ported from ``RQ3_Ruche_2026-12-11/design.py:graph``).

    Exactly ``m = round(expected_degree * d / 2)`` edges are drawn without replacement among the pairs
    ``i < j`` of a topological order, with pair weights
      ``tiered``  4 tiers of consecutive nodes; weight 0 within a tier, 4 between adjacent tiers,
                  1 for a gap of two tiers or more (Paul's "layered");
      ``hub``     2 random hubs; weight 12 for pairs touching a hub, 1 otherwise;
      ``modular`` 3 random modules; weight 10 within a module, 1 across.
    The weights are Paul's. Unlike ``er`` (binomial edge count), the edge count is fixed, as in RQ3.
    """
    i, j = np.triu_indices(d, 1)
    if graph == "tiered":
        tier = np.arange(d) * 4 // d
        w = np.choose(np.clip(tier[j] - tier[i], 0, 2), [0.0, 4.0, 1.0])
    elif graph == "hub":
        hubs = rng.choice(d, size=min(2, d), replace=False)
        w = np.where(np.isin(i, hubs) | np.isin(j, hubs), 12.0, 1.0)
    else:
        module = rng.permutation(np.arange(d) % 3)
        w = np.where(module[i] == module[j], 10.0, 1.0)
    m = int(min(round(expected_degree * d / 2), np.count_nonzero(w)))
    A = np.zeros((d, d), dtype=int)
    if m > 0:
        chosen = rng.choice(len(i), size=m, replace=False, p=w / w.sum())
        A[i[chosen], j[chosen]] = 1
    return A


def random_dag(d: int, expected_degree: float, graph: str, rng: np.random.Generator) -> np.ndarray:
    """DAG on ``d`` nodes with mean total degree ``expected_degree`` (in + out), random node order.

    ``er``: every pair (in a random order) is an edge with probability ``expected_degree / (d - 1)``.
    ``sf``: preferential attachment (Barabasi-Albert); each new node links to
    ``m = max(1, round(expected_degree / 2))`` earlier nodes chosen with probability
    proportional to their degree + 1, edges point from the earlier node to the new one,
    so the oldest nodes become hubs with many children.
    ``tiered`` / ``hub`` / ``modular``: RQ3's structured families, see :func:`_weighted_family_dag`.
    """
    if d < 2:
        return np.zeros((d, d), dtype=int)
    if graph in WEIGHTED_FAMILIES:
        A = _weighted_family_dag(d, expected_degree, graph, rng)
    elif graph == "er":
        p = min(1.0, expected_degree / (d - 1))
        A = np.triu((rng.random((d, d)) < p).astype(int), k=1)
    elif graph == "sf":
        m = max(1, int(round(expected_degree / 2)))
        A = np.zeros((d, d), dtype=int)
        deg = np.zeros(d)
        for new in range(1, d):
            k = min(m, new)
            w = deg[:new] + 1.0
            parents = rng.choice(new, size=k, replace=False, p=w / w.sum())
            A[parents, new] = 1
            deg[parents] += 1
            deg[new] += k
    else:
        raise ValueError(f"graph must be one of {GRAPH_TYPES}")
    perm = rng.permutation(d)                     # random labels: order != topological order
    return A[np.ix_(perm, perm)]


def topological_order(A: np.ndarray) -> List[int]:
    indeg = A.sum(0).astype(int).copy()
    order, ready = [], [i for i in range(len(A)) if indeg[i] == 0]
    while ready:
        i = ready.pop()
        order.append(i)
        for j in np.flatnonzero(A[i]):
            indeg[j] -= 1
            if indeg[j] == 0:
                ready.append(j)
    if len(order) != len(A):
        raise ValueError("graph has a cycle")
    return order


def choose_hidden(A: np.ndarray, k: int, strategy: str, rng: np.random.Generator) -> np.ndarray:
    """Indices of the ``k`` nodes to mask in DAG ``A``.

    ``random``   uniformly at random;
    ``source``   root-like nodes: fewest parents, then most children (classic hidden confounders);
    ``mediator`` nodes with both parents and children, largest in-degree x out-degree first;
    ``hub``      highest total degree.
    Ties are broken at random; when a strategy runs out of eligible nodes it is completed at random.
    """
    d = len(A)
    indeg, outdeg = A.sum(0), A.sum(1)
    tie = rng.random(d)
    if strategy == "random":
        return np.sort(rng.choice(d, k, replace=False))
    if strategy == "source":
        order = np.lexsort((tie, -outdeg, indeg))
    elif strategy == "mediator":
        score = np.where((indeg > 0) & (outdeg > 0), indeg * outdeg, -1)
        order = np.lexsort((tie, -score))
    elif strategy == "hub":
        order = np.lexsort((tie, -(indeg + outdeg)))
    else:
        raise ValueError(f"masking must be one of {MASKINGS}")
    return np.sort(order[:k])


def hidden_reach(A: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """``R[i, j] = 1`` iff there is a directed path i -> ... -> j (length >= 1) whose
    intermediate nodes are all hidden."""
    d = len(A)
    is_h = np.zeros(d, bool)
    is_h[list(hidden)] = True
    R = np.zeros((d, d), dtype=int)
    for s in range(d):
        stack = list(np.flatnonzero(A[s]))
        seen = set()
        while stack:
            v = stack.pop()
            if v in seen:
                continue
            seen.add(v)
            R[s, v] = 1
            if is_h[v]:
                stack.extend(np.flatnonzero(A[v]))
    return R


def latent_projection(A: np.ndarray, hidden: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Latent projection (ADMG) of DAG ``A`` onto its observed nodes.

    Returns ``(observed_idx, D, B)``:
    ``D[a, b] = 1`` iff ``a -> b`` in the projection (a directed path from a to b whose
    intermediate nodes are all hidden: a direct effect, possibly mediated by hidden nodes);
    ``B`` symmetric, ``B[a, b] = 1`` iff ``a <-> b`` (a hidden node reaches both a and b through
    hidden-only paths: hidden confounding).
    """
    d = len(A)
    obs = np.array([i for i in range(d) if i not in set(hidden)], dtype=int)
    R = hidden_reach(A, hidden)
    D = R[np.ix_(obs, obs)].copy()
    np.fill_diagonal(D, 0)
    B = np.zeros_like(D)
    for h in hidden:
        ch = np.flatnonzero(R[h, obs])
        for a in ch:
            for b in ch:
                if a != b:
                    B[a, b] = 1
    return obs, D, B


def _ancestors(A: np.ndarray, nodes) -> np.ndarray:
    """Boolean mask of the ancestors of ``nodes`` (including themselves)."""
    anc = np.zeros(len(A), bool)
    stack = list(nodes)
    while stack:
        v = stack.pop()
        if anc[v]:
            continue
        anc[v] = True
        stack.extend(np.flatnonzero(A[:, v]))
    return anc


def d_separated(A: np.ndarray, a: int, b: int, Z) -> bool:
    """d-separation of a and b given Z in DAG A (moralised ancestral graph)."""
    Z = set(Z)
    anc = _ancestors(A, [a, b, *Z])
    idx = np.flatnonzero(anc)
    sub = A[np.ix_(idx, idx)]
    M = ((sub + sub.T) > 0)
    for j in range(len(idx)):                       # marry parents
        pa = np.flatnonzero(sub[:, j])
        for u in pa:
            M[u, pa] = True
    np.fill_diagonal(M, False)
    pos = {v: k for k, v in enumerate(idx)}
    blocked = {pos[z] for z in Z}
    seen, stack = {pos[a]}, [pos[a]]
    while stack:
        v = stack.pop()
        for w in np.flatnonzero(M[v]):
            if w == pos[b]:
                return False
            if w not in seen and w not in blocked:
                seen.add(w)
                stack.append(w)
    return True


def mag_skeleton(A: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """Adjacency (symmetric 0/1) of the MAG over the observed nodes.

    Two observed nodes are adjacent iff no set of observed nodes d-separates them (an
    inducing path relative to the hidden nodes). This is the skeleton FCI estimates.
    Non-adjacent observed nodes are always d-separated by their observed ancestors
    (Spirtes, Meek & Richardson 1999), so one d-separation test per pair suffices.
    """
    hid = set(int(h) for h in hidden)
    obs = [i for i in range(len(A)) if i not in hid]
    S = np.zeros((len(obs), len(obs)), dtype=int)
    for x in range(len(obs)):
        for y in range(x + 1, len(obs)):
            a, b = obs[x], obs[y]
            if A[a, b] or A[b, a]:
                S[x, y] = S[y, x] = 1
                continue
            anc = _ancestors(A, [a, b])
            Z = [v for v in np.flatnonzero(anc) if v not in hid and v not in (a, b)]
            if not d_separated(A, a, b, Z):
                S[x, y] = S[y, x] = 1
    return S


def mag_skeleton_causallearn(A: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """Same as :func:`mag_skeleton` via causal-learn's ``dag2pag`` (slow; used to test it)."""
    from causallearn.graph.Dag import Dag
    from causallearn.graph.GraphNode import GraphNode
    from causallearn.utils.DAG2PAG import dag2pag

    d = len(A)
    nodes = [GraphNode(f"V{i}") for i in range(d)]
    g = Dag(nodes)
    for i, j in zip(*np.nonzero(A)):
        g.add_directed_edge(nodes[i], nodes[j])
    pag = dag2pag(g, [nodes[h] for h in hidden])
    names = [n.get_name() for n in pag.get_nodes()]
    obs = [i for i in range(d) if i not in set(hidden)]
    pos = {int(nm[1:]): k for k, nm in enumerate(names)}
    G = pag.graph
    S = np.zeros((len(obs), len(obs)), dtype=int)
    for a, ia in enumerate(obs):
        for b, ib in enumerate(obs):
            if a != b and G[pos[ia], pos[ib]] != 0:
                S[a, b] = 1
    return ((S + S.T) > 0).astype(int)
