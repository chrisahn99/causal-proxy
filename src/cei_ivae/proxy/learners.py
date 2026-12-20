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

**u as context (common ground, Section 3.7).** ``nodes_learner(..., context=U_ctx)`` makes every CI test of
the causal-learn learners condition on the one-hot u as well, through the registered CI test
:class:`ContextCIT` (``"cg_context"``), which also lets them use GCM. ``context_node=u`` instead adds u as
one categorical *node* in tier 0 (JCI-FCI). Results keep their output type: ``fci_nodes`` returns its PAG
endpoint marks over X (``marks``), so that :mod:`cei_ivae.proxy.scoring` can score ``<->`` as no edge.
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
    output: str = "cpdag"                              # cpdag | pag | camuv (scoring rule, see scoring.py)
    marks: Optional[np.ndarray] = None                 # pag: causal-learn endpoint matrix over X


# ----------------------------------------------------------------------------
# a causal-learn CI test that always conditions on a context block (u) and can be GCM
# ----------------------------------------------------------------------------
def _anova_f_p(y: np.ndarray, labels: np.ndarray) -> float:
    from scipy.stats import f_oneway
    groups = [y[labels == lv] for lv in np.unique(labels)]
    groups = [g for g in groups if len(g) > 1]
    if len(groups) < 2:
        return 1.0
    p = f_oneway(*groups).pvalue
    return 1.0 if not np.isfinite(p) else float(p)


def _make_context_cit():
    try:
        from causallearn.utils.cit import CIT_Base, register_ci_test
    except ImportError:            # causal-learn < 0.1.4: no custom CI tests
        return None

    class ContextCIT(CIT_Base):
        """CI test for causal-learn learners: ``X ⫫ Y | data[:, S], ctx`` with ``method`` fisherz / gcm / kci.

        ``context_node`` (an index into ``data`` and the integer labels ``u_labels``): that column is u as a
        categorical node. In a conditioning set it enters as its dummies; when it is tested, the test is
        an F-test of the other variable on the dummies given the rest (fisherz), or, for nonlinear tests,
        a Bonferroni pair of ANOVA F-tests on the (RFF) residual and on its square, so that a u that
        modulates variances only is not invisible."""

        def __init__(self, data, ctx=None, ci_method="fisherz", regressor="rff", seed=0, context_node=None,
                     u_labels=None, kci_width="empirical", **kwargs):
            super().__init__(data, **kwargs)
            self.check_cache_method_consistent("cg_context", f"{ci_method}|{regressor}|{seed}|{context_node}")
            self.ctx = np.zeros((len(data), 0)) if ctx is None else np.asarray(ctx, float)
            self.meth, self.regressor, self.seed, self.kci_width = ci_method, regressor, seed, kci_width
            self.cnode = context_node
            self.labels = None if u_labels is None else np.asarray(u_labels)
            if self.labels is not None:
                lv = np.unique(self.labels)
                self.dummies = (self.labels[:, None] == lv[None, 1:]).astype(float)

        def _W(self, S):
            """(continuous conditioning columns, linear context columns: dummies of u and ctx)."""
            W = self.data[:, [v for v in S if v != self.cnode]]
            C = [self.ctx]
            if self.cnode is not None and self.cnode in S:
                C.append(self.dummies)
            return W, np.column_stack(C)

        def __call__(self, X, Y, condition_set=None):
            Xs, Ys, S, key = self.get_formatted_XYZ_and_cachekey(X, Y, condition_set)
            if key in self.pvalue_cache:
                return self.pvalue_cache[key]
            from .citests import _NONPAR, residualize
            a, b = Xs[0], Ys[0]
            W, C = self._W(S)
            if self.cnode is not None and self.cnode in (a, b):
                y = self.data[:, b if a == self.cnode else a]
                if self.meth == "fisherz":
                    from scipy.stats import f as fdist
                    r0 = residualize(y, W, "linear", ctx=C)
                    r1 = residualize(y, W, "linear", ctx=np.column_stack([C, self.dummies]))
                    q, n = self.dummies.shape[1], len(y)
                    dof = max(n - W.shape[1] - C.shape[1] - q - 1, 1)
                    F = ((r0 @ r0 - r1 @ r1) / q) / max(r1 @ r1 / dof, 1e-300)
                    p = float(1 - fdist.cdf(F, q, dof))
                else:
                    r = residualize(y, W, self.regressor, seed=self.seed, ctx=C)
                    p = min(1.0, 2 * min(_anova_f_p(r, self.labels), _anova_f_p(r ** 2, self.labels)))
            elif self.meth == "fisherz":
                from scipy.stats import norm
                ra = residualize(self.data[:, a], W, "linear", ctx=C)
                rb = residualize(self.data[:, b], W, "linear", ctx=C)
                r = float(np.clip(ra @ rb / np.sqrt(max((ra @ ra) * (rb @ rb), 1e-300)), -0.9999999, 0.9999999))
                dof = max(len(ra) - W.shape[1] - C.shape[1] - 3, 1)
                p = float(2 * (1 - norm.cdf(abs(np.sqrt(dof) * np.arctanh(r)))))
            else:
                p = float(_NONPAR[self.meth](self.data[:, a], self.data[:, b], W, regressor=self.regressor,
                                             seed=self.seed, kci_width=self.kci_width, ctx=C))
            self.pvalue_cache[key] = p
            return p

    register_ci_test("cg_context", ContextCIT)
    return ContextCIT


ContextCIT = _make_context_cit()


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


def _tier_bk(tiers):
    from causallearn.graph.GraphNode import GraphNode
    from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
    bk = BackgroundKnowledge()
    for t, tier in enumerate(tiers):
        for name in tier:
            bk.add_node_to_tier(GraphNode(name), t)
    return bk


def nodes_learner(name: str, X: np.ndarray, Z: np.ndarray, ci_test: str = "fisherz", alpha: float = 0.01,
                  max_k: Optional[int] = 3, use_tiers: bool = True, context: Optional[np.ndarray] = None,
                  context_node: Optional[np.ndarray] = None, regressor: str = "rff",
                  seed: int = 0, kci_width: str = "empirical") -> LearnerResult:
    """``pc_nodes`` | ``fci_nodes`` | ``ges_nodes`` on the matrix [Z, X] (and u, see the module docstring).

    ``context``: (n, e) block every CI test conditions on (one-hot u without its first level).
    ``context_node``: (n,) integer labels of u, added as one categorical node in tier 0 (JCI)."""
    from ..causal.pc import causallearn_to_adj, run_pc
    t0 = time.time()
    k, d = Z.shape[1], X.shape[1]
    zn, xn = _names(k, d)
    data = np.column_stack([Z, X]) if k else X
    names = zn + xn
    info: dict = {"latents_as_nodes": bool(k)}
    oriented = True
    custom = ((context is not None and context.shape[1] > 0) or context_node is not None or ci_test == "gcm"
              or (ci_test == "kci" and kci_width != "empirical"))
    off = 0                                           # columns before Z in `data`
    tiers = [zn, xn] if (use_tiers and k) else None
    kw = {}
    if context_node is not None:
        data = np.column_stack([np.asarray(context_node, float), data])
        names = ["u"] + names
        off = 1
        tiers = [["u"]] + (tiers if tiers else [zn + xn])   # JCI: u exogenous, nothing points into it
    if custom:
        if ContextCIT is None:
            raise ImportError("u as context needs causal-learn >= 0.1.4 (register_ci_test)")
        kw = dict(ctx=context, ci_method=ci_test, regressor=regressor, seed=seed, kci_width=kci_width,
                  context_node=0 if context_node is not None else None, u_labels=context_node)
    test_name = "cg_context" if custom else ci_test
    if name == "pc_nodes":
        if custom:
            from causallearn.search.ConstraintBased.PC import pc
            cg = pc(np.asarray(data, float), alpha=alpha, indep_test=test_name, stable=True,
                    background_knowledge=_tier_bk(tiers) if tiers else None, node_names=list(names),
                    show_progress=False, verbose=False, **({"max_k": max_k} if max_k is not None else {}), **kw)
            full = causallearn_to_adj(cg.G.graph)
            E = cg.G.graph
        else:
            g = run_pc(data, names, alpha=alpha, indep_test=ci_test, tiers=tiers, max_k=max_k)
            full = g.adj
            E = g.raw.G.graph
        xx = E[off + k:, off + k:]
        info["n_bidirected"] = int(((xx == 1) & (xx.T == 1)).sum() // 2)   # PC orientation conflicts
    elif name == "fci_nodes":
        from causallearn.search.ConstraintBased.FCI import fci
        with contextlib.redirect_stdout(io.StringIO()):
            G, _ = fci(data, test_name, float(alpha), depth=-1 if max_k is None else int(max_k), verbose=False,
                       show_progress=False, node_names=names,
                       background_knowledge=_tier_bk(tiers) if tiers else None, **kw)
        E = G.graph
        full = ((E != 0) | (E.T != 0)).astype(int)
        xx = E[off + k:, off + k:]
        info["n_bidirected"] = int(((xx == 1) & (xx.T == 1)).sum() // 2)
        oriented = False
    elif name == "ges_nodes":
        from causallearn.search.ScoreBased.GES import ges
        with contextlib.redirect_stdout(io.StringIO()):
            rec = ges(data, score_func="local_score_BIC", node_names=names)
        full = causallearn_to_adj(rec["G"].graph)
    else:
        raise ValueError(name)
    adj = full[off + k:, off + k:]
    fp = {j: [l for l in range(k) if full[off + l, off + k + j] or full[off + k + j, off + l]]
          for j in range(d)} if k else {}
    info["seconds"] = round(time.time() - t0, 3)
    if name == "fci_nodes":      # oriented=False keeps the legacy proj_* columns as they were
        return LearnerResult(adj=adj, footprints=fp, oriented=False, info=info, output="pag",
                             marks=E[off + k:, off + k:].copy())
    if name == "pc_nodes":       # marks kept so that the common-ground scoring drops <-> conflicts
        return LearnerResult(adj=adj, footprints=fp, oriented=oriented, info=info,
                             marks=E[off + k:, off + k:].copy())
    return LearnerResult(adj=adj, footprints=fp, oriented=oriented, info=info)
