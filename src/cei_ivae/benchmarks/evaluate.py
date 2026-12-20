"""
Benchmark-specific scoring that complements :mod:`cei_ivae.synthetic.evaluate` (whose
``graph_scores`` gives the skeleton, spurious-edge and DAG-orientation metrics).

* :func:`dag_to_cpdag` -- the CPDAG (Markov equivalence class) of a DAG.
* :func:`cpdag_scores` -- orientation judged against the CPDAG instead of the DAG. PC returns a CPDAG:
  an edge it leaves undirected because no conditional independence can orient it is *correct* here,
  while ``dag_orient_acc`` counts it as not correct. Example: for the chain a -> b -> c the CPDAG is
  a - b - c, so PC's a - b - c scores 2/2 here and 0/2 against the DAG.
* :func:`convention_check` -- does the data agree with ``A[i, j] = 1`` meaning ``i -> j``, or with the
  transpose? Uses pairs that are (conditionally) independent under one reading and dependent under the other
  (a collider a -> c <- b gives a _||_ b; read backwards it is a fork, a <- c -> b, which gives a dependence).
* :func:`root_dependence` -- dependence between root nodes, which a complete DAG says are independent:
  a high value means a common cause missing from the reference graph.

Convention: ``A[i, j] = 1, A[j, i] = 0`` means ``i -> j``; both 1 means ``i - j``.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from ..metrics import skeleton
from ..synthetic.graphs import d_separated


def dag_to_cpdag(A: np.ndarray) -> np.ndarray:
    """CPDAG of DAG ``A`` (compelled edges directed, reversible edges both ways), via causal-learn."""
    from causallearn.graph.Dag import Dag
    from causallearn.graph.GraphNode import GraphNode
    from causallearn.utils.DAG2CPDAG import dag2cpdag

    d = len(A)
    nodes = [GraphNode(f"V{i}") for i in range(d)]
    g = Dag(nodes)
    for i, j in zip(*np.nonzero(A)):
        g.add_directed_edge(nodes[i], nodes[j])
    G = dag2cpdag(g).graph                       # causal-learn: G[j, i] = 1 and G[i, j] = -1 means i -> j
    C = np.zeros((d, d), dtype=int)
    for i in range(d):
        for j in range(d):
            if i == j:
                continue
            if (G[j, i] == 1 and G[i, j] == -1) or (G[i, j] == -1 and G[j, i] == -1):
                C[i, j] = 1
    return C


def cpdag_scores(true_cpdag: np.ndarray, est: np.ndarray) -> Dict[str, float]:
    """Orientation of the estimated graph against the true CPDAG, on the true positives of the skeleton.

    ``cpdag_orient_correct``  same mark as the CPDAG (directed the same way, or undirected in both);
    ``cpdag_orient_reversed`` directed in both, opposite ways;
    ``cpdag_orient_missed``   compelled (directed) in the CPDAG but left undirected;
    ``cpdag_orient_over``     reversible (undirected) in the CPDAG but directed in the estimate;
    ``cpdag_shd``             FP + FN + every wrong mark (the SHD between two CPDAGs).
    """
    p = len(est)
    iu = np.triu_indices(p, 1)
    st, se = skeleton(true_cpdag).astype(bool), skeleton(est).astype(bool)
    tp = int((st & se)[iu].sum()); fp = int((~st & se)[iu].sum()); fn = int((st & ~se)[iu].sum())
    correct = reversed_ = missed = over = 0
    for i, j in zip(*iu):
        if not (st[i, j] and se[i, j]):
            continue
        t, e = (true_cpdag[i, j], true_cpdag[j, i]), (est[i, j], est[j, i])
        if t == e:
            correct += 1
        elif e == (1, 1):
            missed += 1
        elif t == (1, 1):
            over += 1
        else:
            reversed_ += 1
    n_comp = int(sum(1 for i, j in zip(*iu) if st[i, j] and true_cpdag[i, j] != true_cpdag[j, i]))
    return dict(cpdag_n_compelled=n_comp, cpdag_n_reversible=int(st[iu].sum()) - n_comp,
                cpdag_orient_correct=correct, cpdag_orient_reversed=reversed_,
                cpdag_orient_missed=missed, cpdag_orient_over=over,
                cpdag_orient_acc=correct / tp if tp else np.nan,
                cpdag_shd=fp + fn + reversed_ + missed + over)


def _partial_corr(C: np.ndarray, a: int, b: int, S) -> float:
    idx = [a, b, *S]
    P = np.linalg.pinv(C[np.ix_(idx, idx)])
    return float(-P[0, 1] / np.sqrt(P[0, 0] * P[1, 1]))


def convention_check(A: np.ndarray, X: np.ndarray) -> Dict[str, float]:
    """Compare the mean |partial corr| of the pairs that ``A`` says are independent with that of the pairs
    that ``A.T`` says are independent, on pairs where the two readings disagree.

    For each non-adjacent pair (a, b) the conditioning sets tried are: the empty set, the parents of a and b
    under ``A``, and their parents under ``A.T``. The first set that is a separator under one reading and not
    under the other gives the pair's |partial correlation|, filed under that reading.
    With the right convention the first group is close to 0 and below the second. ``verdict`` is
    ``"A[i,j]: i->j"``, ``"A[i,j]: j->i"`` or ``"undetermined"`` (no disagreeing pairs).
    """
    d = len(A)
    C = np.corrcoef(X, rowvar=False)
    fwd, rev = [], []
    for a in range(d):
        for b in range(a + 1, d):
            if A[a, b] or A[b, a]:
                continue
            cands = [[], *[sorted(set(np.flatnonzero(M[:, a])) | set(np.flatnonzero(M[:, b])) - {a, b})
                           for M in (A, A.T)]]
            for S in cands:
                s_f, s_r = d_separated(A, a, b, S), d_separated(A.T, a, b, S)
                if s_f != s_r:
                    (fwd if s_f else rev).append(abs(_partial_corr(C, a, b, S)))
                    break
    m_f = float(np.mean(fwd)) if fwd else np.nan
    m_r = float(np.mean(rev)) if rev else np.nan
    if not fwd or not rev:
        verdict = "undetermined"
    else:
        verdict = "A[i,j]: i->j" if m_f < m_r else "A[i,j]: j->i"
    return dict(n_pairs_indep_if_forward=len(fwd), mean_abs_corr_indep_if_forward=m_f,
                n_pairs_indep_if_reversed=len(rev), mean_abs_corr_indep_if_reversed=m_r, verdict=verdict)


def root_dependence(A: np.ndarray, X: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """|Spearman| between pairs of root nodes (no parents in ``A``). In a complete DAG they are independent;
    ``n_root_pairs_dependent`` counts pairs above ``threshold``."""
    from scipy.stats import spearmanr

    roots = np.flatnonzero(A.sum(0) == 0)
    if len(roots) < 2:
        return dict(n_roots=len(roots), n_root_pairs=0, n_root_pairs_dependent=0, max_abs_root_corr=np.nan)
    R = np.atleast_2d(spearmanr(X[:, roots])[0])
    if R.shape == (1, 1):                       # exactly two roots: scipy returns a scalar
        R = np.array([[1.0, R[0, 0]], [R[0, 0], 1.0]])
    v = np.abs(R[np.triu_indices(len(roots), 1)])
    return dict(n_roots=len(roots), n_root_pairs=len(v), n_root_pairs_dependent=int((v > threshold).sum()),
                max_abs_root_corr=float(v.max()))
