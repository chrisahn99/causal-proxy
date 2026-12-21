"""
Common-ground scoring of the learned-proxy paper (``docs/COMMON_GROUND.md``, Sections 3-4).

Target. ``G*[X]``: the direct edges among the observed variables (directed part of the latent projection
onto X ∪ {u}; in our generator H are roots whose only parent is u, so it is the X-X DAG). The proxy ẑ is
never a node of the scored graph.

Pair classes. Every unordered pair {a, b} of observed variables falls in exactly one class:

=====  ===================================================  =================  ================
class  definition                                           error              mechanism
=====  ===================================================  =================  ================
``T``  adjacent in G*[X] (also when the pair shares an H)   missed => recall   M2 (thinning)
``C``  non-adjacent and sharing a hidden parent             linked             M1 (residual)
``O``  every other pair                                     linked             M2 (collider)
=====  ===================================================  =================  ================

Children of *different* confounders are ``O``: they are dependent only through u, which every common-ground
learner conditions on (u is part of the observed set; Section 3.7).

Scoring rules per output type (Section 3.6), applied by :func:`xx_skeleton`:

==========  ===========================================  =======================================
output      counts as an X-X edge                         counts as no X-X edge
==========  ===========================================  =======================================
``cpdag``   any edge (PC, GES, pc_always, LRpS+GES, ...)  no edge
``pag``     ``->``, ``o->``, ``o-o``, ``--``              ``<->`` (strict variant: also ``o-o``)
``camuv``   directed edges                                UBP/UCP pairs (kept in ``info``)
==========  ===========================================  =======================================

Columns written by :func:`score` (``prefix`` ``skel`` and, for PAGs, ``skel_strict``):

``skel_tp/fp/fn``, ``skel_precision``, ``skel_recall``, ``skel_f1``  skeleton against G*[X]
``n_pairs_T/C/O``, ``T_missed``, ``C_linked``, ``O_linked``           counts per class
``Ou_linked``, ``Ou_linked_share``                                     O pairs of children of different
                                                                      confounders (dependent through u only)
``T_recall``, ``C_linked_share``, ``O_linked_share``                   shares per class (report these)
``ahp``, ``ahr``, ``n_common_adj``                                     arrowhead precision / recall on the
                                                                      pairs adjacent in both the estimate
                                                                      and CPDAG(G*[X]) (Tetrad convention)
``cpdag_shd``                                                          SHD against CPDAG(G*[X])
``cset_precision/recall/f1``                                           confounded set, when the learner
                                                                      gives one

The legacy columns of :mod:`cei_ivae.proxy.metrics` (``proj_*``, ``spurious_*``) are kept unchanged for
the RQ sweeps; note that ``proj_*`` counts an FCI ``<->`` as an edge, the common ground does not.
"""

from __future__ import annotations

import itertools
from typing import Dict, Optional, Sequence

import numpy as np

from ..metrics import skeleton
from ..synthetic.evaluate import Truth

OUTPUTS = ("cpdag", "pag", "camuv")
# causal-learn endpoint codes: G[a, b] is the mark at a on the edge a - b
TAIL, ARROW, CIRCLE = -1, 1, 2


# ----------------------------------------------------------------------------
# estimated X-X skeleton, by output type
# ----------------------------------------------------------------------------
def pag_skeleton(marks: np.ndarray, strict: bool = False) -> np.ndarray:
    """X-X skeleton of a PAG given as a causal-learn endpoint matrix. ``<->`` is no edge; with ``strict``
    a ``o-o`` is no edge either."""
    M = np.asarray(marks)
    adj = (M != 0) & (M.T != 0)
    bidir = (M == ARROW) & (M.T == ARROW)
    adj &= ~bidir
    if strict:
        adj &= ~((M == CIRCLE) & (M.T == CIRCLE))
    np.fill_diagonal(adj, False)
    return adj.astype(int)


def xx_skeleton(res, strict: bool = False) -> np.ndarray:
    """Symmetric 0/1 X-X skeleton of a learner result under the common-ground scoring rules."""
    out = getattr(res, "output", "cpdag")
    if out == "pag":
        if res.marks is None:
            raise ValueError("a PAG result needs its endpoint marks")
        return pag_skeleton(res.marks, strict)
    sk = skeleton(np.asarray(res.adj))           # cpdag; camuv keeps only directed edges in adj
    if res.marks is not None:                    # pc_nodes: an orientation conflict <-> is no X-X edge
        M = np.asarray(res.marks)
        sk[(M == ARROW) & (M.T == ARROW)] = 0
    return sk


def arrowheads(res) -> np.ndarray:
    """``H[a, b] = 1`` iff the estimate has an arrowhead at b on the edge a - b."""
    out = getattr(res, "output", "cpdag")
    if out == "pag":
        M = np.asarray(res.marks)
        return ((M.T == ARROW) & (M != 0)).astype(int)      # mark at b on (a, b) is M[b, a]
    A = np.asarray(res.adj)
    H = ((A == 1) & (A.T == 0)).astype(int)
    if getattr(res, "marks", None) is not None:  # keep the arrowheads of <-> conflicts out
        M = np.asarray(res.marks)
        H[(M == ARROW) & (M.T == ARROW)] = 0
    return H


# ----------------------------------------------------------------------------
# truth
# ----------------------------------------------------------------------------
def dag_to_cpdag(dag: np.ndarray) -> np.ndarray:
    """CPDAG (package convention) of a DAG: v-structures, then Meek rules 1-3. The separating set used for
    a non-adjacent pair is the union of their parents, which contains every non-collider between them."""
    from .learners import orient
    D = np.asarray(dag).astype(int)
    d = len(D)
    sk = skeleton(D)
    sep = {}
    for i, j in itertools.combinations(range(d), 2):
        if not sk[i, j]:
            sep[(i, j)] = tuple(int(v) for v in np.flatnonzero(D[:, i] | D[:, j]) if v not in (i, j))
    return orient(sk, sep)


def pair_classes(truth: Truth) -> Dict[str, np.ndarray]:
    """Boolean masks over the upper-triangle pairs: ``T``, ``C``, ``O`` (disjoint, covering every pair)."""
    p = len(truth.names)
    iu = np.triu_indices(p, 1)
    T = skeleton(truth.D)[iu].astype(bool)
    C = truth.confounded[iu].astype(bool) & ~T
    O = ~T & ~C
    return dict(T=T, C=C, O=O)


def confounded_nodes(truth: Truth) -> np.ndarray:
    """The confounded set: observed variables with at least one hidden parent (Section 3.5)."""
    return truth.hidden_children.astype(bool).any(0) if truth.hidden_children.size else \
        np.zeros(len(truth.names), bool)


# ----------------------------------------------------------------------------
# scores
# ----------------------------------------------------------------------------
def _prf(tp: int, fp: int, fn: int):
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def skeleton_scores(truth: Truth, skel: np.ndarray, prefix: str = "skel") -> Dict[str, float]:
    """Skeleton F1 and the three-way pair split (counts and shares)."""
    p = len(truth.names)
    iu = np.triu_indices(p, 1)
    se = skeleton(np.asarray(skel))[iu].astype(bool)
    cl = pair_classes(truth)
    T, C, O = cl["T"], cl["C"], cl["O"]
    tp, fn = int((se & T).sum()), int((~se & T).sum())
    c_l, o_l = int((se & C).sum()), int((se & O).sum())
    prec, rec, f1 = _prf(tp, c_l + o_l, fn)
    s = "" if prefix == "skel" else prefix[len("skel"):]          # "_strict" suffix for the strict variant
    out = {f"{prefix}_tp": tp, f"{prefix}_fp": c_l + o_l, f"{prefix}_fn": fn, f"{prefix}_precision": prec,
           f"{prefix}_recall": rec, f"{prefix}_f1": f1, f"{prefix}_n_edges": int(se.sum()),
           f"T_missed{s}": fn, f"C_linked{s}": c_l, f"O_linked{s}": o_l,
           f"T_recall{s}": tp / T.sum() if T.sum() else np.nan,
           f"C_linked_share{s}": c_l / C.sum() if C.sum() else np.nan,
           f"O_linked_share{s}": o_l / O.sum() if O.sum() else np.nan}
    if not s:
        # O_u: the O pairs whose two variables both have a hidden parent (children of *different* confounders),
        # dependent only through u; their links are what conditioning on u should remove (Section 3.7)
        cn = confounded_nodes(truth)
        Ou = O & cn[iu[0]] & cn[iu[1]]
        out.update(n_pairs_T=int(T.sum()), n_pairs_C=int(C.sum()), n_pairs_O=int(O.sum()), n_pairs_Ou=int(Ou.sum()),
                   Ou_linked=int((se & Ou).sum()),
                   Ou_linked_share=float((se & Ou).sum() / Ou.sum()) if Ou.sum() else np.nan)
    return out


def orientation_scores(truth: Truth, res, true_cpdag: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Arrowhead precision / recall on common adjacencies against CPDAG(G*[X]), and CPDAG SHD.

    Only pairs adjacent in both the estimated skeleton and the truth count. An undirected edge carries no
    arrowhead, in the estimate and in the reference alike."""
    ref = dag_to_cpdag(truth.D) if true_cpdag is None else true_cpdag
    est_sk = xx_skeleton(res).astype(bool)
    ref_sk = skeleton(ref).astype(bool)
    common = est_sk & ref_sk
    He = arrowheads(res).astype(bool) & common
    Hr = ((ref == 1) & (ref.T == 0)) & common
    tp = int((He & Hr).sum())
    ahp = tp / He.sum() if He.sum() else np.nan
    ahr = tp / Hr.sum() if Hr.sum() else np.nan
    out = dict(n_common_adj=int(np.triu(common, 1).sum()), ahp=ahp, ahr=ahr)
    if getattr(res, "output", "cpdag") == "cpdag":
        E = np.asarray(res.adj).astype(int)
        iu = np.triu_indices(len(E), 1)
        out["cpdag_shd"] = int(sum((E[i, j], E[j, i]) != (ref[i, j], ref[j, i]) for i, j in zip(*iu)))
    return out


def confounded_set_scores(truth: Truth, est: Optional[np.ndarray]) -> Dict[str, float]:
    if est is None:
        return {}
    t, e = confounded_nodes(truth), np.asarray(est, bool)
    tp, fp, fn = int((t & e).sum()), int((~t & e).sum()), int((t & ~e).sum())
    prec, rec, f1 = _prf(tp, fp, fn)
    return dict(cset_size=int(e.sum()), cset_precision=prec, cset_recall=rec, cset_f1=f1)


def estimated_confounded_set(res, provider=None) -> Optional[np.ndarray]:
    """The confounded set a learner output implies, or None if it gives none (Section 3.5):
    PAG -> nodes incident to a ``<->``; CAM-UV -> endpoints of UBP/UCP pairs; latents as nodes -> nodes
    with a non-empty footprint. ``pc_always`` needs the separate test :func:`loo_confounded_set`."""
    out = getattr(res, "output", "cpdag")
    if out == "pag":
        M = np.asarray(res.marks)
        return ((M == ARROW) & (M.T == ARROW)).any(1)
    if out == "camuv":
        d = len(res.adj)
        s = np.zeros(d, bool)
        for a, b in res.info.get("confounded_pairs", []):
            s[[a, b]] = True
        return s
    if res.info.get("latents_as_nodes") and res.footprints:
        d = len(res.adj)
        return np.array([len(res.footprints.get(j, [])) > 0 for j in range(d)])
    return None


def loo_confounded_set(tester, cpdag: np.ndarray, alpha: float = 0.01, max_mb: int = 8,
                       mode: str = "mb") -> np.ndarray:
    """Always-conditioning learners: X_j is flagged if ``X_j ⫫̸ ẑ^(-j) | X_MB(j), u`` (Section 3.5).

    The Markov blanket is read off the estimated CPDAG (parents, children, undirected neighbours and the
    other parents of children; truncated to ``max_mb`` variables). ẑ^(-j) is the block of
    ``provider.node_key(j)`` (leave-one-out for ``lpo_exact``, leave-block-out for ``lpo_blocks``; for an
    in-sample proxy it still contains X_j, which the caller should keep in mind). Each latent column is
    tested given the others with a Bonferroni correction over the k columns.
    ``mode`` chooses the conditioning set:

    - ``"mb"`` (the spec's construction): the full Markov blanket.
    - ``"pa_und"`` (recommended): parents and undirected neighbours only, no children and no spouses.
    - ``"pa"``: directed parents only.

    Conditioning on a child that has a hidden parent opens the collider X_j -> X_c <- H. In ``"mb"`` mode
    this flags the *parents* of confounded nodes: 39 of 42 false positives in the confounded-set pilot,
    with the oracle at c = 4 and 10 (docs/COMMON_GROUND.md, Section 6). ``"pa_und"`` removes most of them.
    Undirected neighbours that are confounded children still cause some.
    *Untested construction, optional: keep it only if the oracle reaches confounded-set F1 > 0.9.*"""
    A = np.asarray(cpdag).astype(int)
    d, k = A.shape[0], tester.k
    flags = np.zeros(d, bool)
    if k == 0:
        return flags
    for j in range(d):
        pa = set(np.flatnonzero(A[:, j] & (1 - A[j, :]))) | set(np.flatnonzero(A[:, j] & A[j, :]))
        ch = set(np.flatnonzero(A[j, :] & (1 - A[:, j])))
        sp = {int(v) for c in ch for v in np.flatnonzero(A[:, c] & (1 - A[c, :])) if v != j}
        und = set(np.flatnonzero(A[:, j] & A[j, :]))
        S_ = {"mb": pa | ch | sp, "pa_und": pa, "pa": pa - und}[mode]
        mb = sorted(S_ - {j})[:max_mb]
        p_min = min(tester.test_latent(l, j, mb) for l in range(k))
        flags[j] = p_min * k < alpha
    return flags


def score(truth: Truth, res, provider=None, tester=None, with_orientation: bool = True,
          loo_cset: bool = False, alpha: float = 0.01, true_cpdag: Optional[np.ndarray] = None,
          loo_mode: str = "mb") -> Dict[str, float]:
    """All common-ground columns for one learner run."""
    out = skeleton_scores(truth, xx_skeleton(res))
    if getattr(res, "output", "cpdag") == "pag":
        out.update(skeleton_scores(truth, xx_skeleton(res, strict=True), prefix="skel_strict"))
    if with_orientation and (getattr(res, "oriented", True) or getattr(res, "output", "") == "pag"):
        out.update(orientation_scores(truth, res, true_cpdag))
    est = estimated_confounded_set(res, provider)
    if est is None and loo_cset and tester is not None and tester.k > 0:
        est = loo_confounded_set(tester, res.adj, alpha=alpha, mode=loo_mode)
    out.update(confounded_set_scores(truth, est))
    return out


# ----------------------------------------------------------------------------
# stability
# ----------------------------------------------------------------------------
def jaccard_distance(A: np.ndarray, B: np.ndarray) -> float:
    """|E_A Δ E_B| / |E_A ∪ E_B| over unordered pairs; 0 when both skeletons are empty (RQ3's rule)."""
    iu = np.triu_indices(len(A), 1)
    a, b = skeleton(np.asarray(A))[iu].astype(bool), skeleton(np.asarray(B))[iu].astype(bool)
    union = int((a | b).sum())
    return float((a ^ b).sum() / union) if union else 0.0


def flips_by_class(truth: Truth, A: np.ndarray, B: np.ndarray) -> Dict[str, float]:
    """Jaccard distance between two skeletons and the flipped pairs split by class: a flip on a ``C`` pair
    is M1-like, a flip on a ``T`` or ``O`` pair M2-like."""
    iu = np.triu_indices(len(A), 1)
    a, b = skeleton(np.asarray(A))[iu].astype(bool), skeleton(np.asarray(B))[iu].astype(bool)
    cl = pair_classes(truth)
    out = dict(jaccard=jaccard_distance(A, B), n_flips=int((a ^ b).sum()))
    for c, m in cl.items():
        out[f"flips_{c}"] = int(((a ^ b) & m).sum())
    return out


# ----------------------------------------------------------------------------
# sortability (Reisach, Seiler & Weichwald)
# ----------------------------------------------------------------------------
def r2_sortability(X: np.ndarray, dag: np.ndarray) -> float:
    """Share of directed paths (counted once per length, as in CausalDisco's ``sortability``) along which
    R^2(X_j | X_{-j}) increases; ties count one half. 0.5 = uninformative; near 1 = a sort-and-regress
    baseline can exploit the simulation."""
    X = np.asarray(X, float)
    d = X.shape[1]
    r2 = np.empty(d)
    for j in range(d):
        A = np.column_stack([np.delete(X, j, 1), np.ones(len(X))])
        res = X[:, j] - A @ np.linalg.lstsq(A, X[:, j], rcond=None)[0]
        r2[j] = 1 - res.var() / max(X[:, j].var(), 1e-12)
    E = np.asarray(dag).astype(bool)
    Ek = E.copy()
    n_paths = n_ok = 0.0
    for _ in range(d - 1):
        if not Ek.any():
            break
        n_paths += Ek.sum()
        n_ok += (Ek & (r2[:, None] < r2[None, :])).sum() + 0.5 * (Ek & (r2[:, None] == r2[None, :])).sum()
        Ek = (Ek.astype(int) @ E.astype(int)) > 0
    return float(n_ok / n_paths) if n_paths else np.nan
