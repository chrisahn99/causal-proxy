"""
Query-level tools: which CI decisions differ between two proxies, and which edges follow from them.

PC is adaptive: once two runs disagree on one test, they ask different questions. Comparing final graphs therefore mixes
the effect of the proxy on a *given* test with the effect of the search. Three separate analyses:

* :func:`oracle_bank`: queries fixed in advance from the true graph, identical for every proxy;
* :func:`union_queries` + :func:`replay`: every query that either search asked, replayed under both proxies;
* :func:`first_divergence`: for each pair whose edge differs, whether the first disagreement is a *test* (same query,
  other decision) or was inherited from earlier disagreements on other pairs (the runs asked different queries).
"""

from __future__ import annotations

import itertools
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .scoring import pair_classes

Query = Tuple[int, int, Tuple[int, ...]]


class RecordingTester:
    """Wraps a ``CITester`` and logs each pair query with its p-value, in the order PC asks them."""

    def __init__(self, tester):
        self.tester, self.log = tester, {}
        self.d, self.k = tester.d, tester.k

    @property
    def n_tests(self) -> int:
        return self.tester.n_tests

    def test_pair(self, i: int, j: int, S: Sequence[int] = ()) -> float:
        q = (int(i), int(j), tuple(sorted(int(s) for s in S)))
        if q not in self.log:
            self.log[q] = self.tester.test_pair(*q)
        return self.log[q]

    def test_latent(self, *a, **kw):
        return self.tester.test_latent(*a, **kw)


def oracle_bank(truth) -> pd.DataFrame:
    """One query per pair, read off the true X-X DAG: S = parents of the later endpoint, without the other endpoint.

    For a non-adjacent pair, S together with H d-separates the pair (local Markov property), so the correct decision is
    "independent". For an adjacent pair it is the query that isolates the direct effect; the correct decision is
    "dependent". Columns ``i, j, S, cls`` (T / C / O), ``truth_dep``."""
    from ..synthetic.graphs import topological_order
    D = np.asarray(truth.D).astype(int)
    pos = np.empty(len(D), int)
    pos[np.asarray(topological_order(D))] = np.arange(len(D))
    cl = pair_classes(truth)
    rows = []
    for m, (i, j) in enumerate(itertools.combinations(range(len(D)), 2)):
        last, other = (j, i) if pos[j] > pos[i] else (i, j)
        S = tuple(int(v) for v in np.flatnonzero(D[:, last]) if v != other)
        c = next(c for c in "TCO" if cl[c][m])
        rows.append(dict(i=i, j=j, S=S, cls=c, truth_dep=c == "T"))
    return pd.DataFrame(rows)


def replay(tester, queries: Iterable[Query]) -> np.ndarray:
    return np.array([tester.test_pair(i, j, S) for i, j, S in queries])


def union_queries(*logs: Dict[Query, float]) -> List[Query]:
    return list(dict.fromkeys(q for log in logs for q in log))


def first_divergence(log_a: Dict[Query, float], log_b: Dict[Query, float], alpha: float) -> pd.DataFrame:
    """One row per pair. ``kind``: ``none`` (same queries, same decisions), ``test`` (the first difference is a
    different decision on the same query) or ``search`` (the first difference is a different query). ``level`` is |S|
    there; ``edge_a`` / ``edge_b`` say whether the pair is adjacent at the end."""
    seq = [{}, {}]
    for s, log in zip(seq, (log_a, log_b)):
        for (i, j, S), p in log.items():
            s.setdefault((i, j), []).append((S, p > alpha))
    rows = []
    for pair in sorted(set(seq[0]) | set(seq[1])):
        a, b = seq[0].get(pair, []), seq[1].get(pair, [])
        kind, level = "none", np.nan
        for m in range(max(len(a), len(b))):
            if m >= len(a) or m >= len(b) or a[m][0] != b[m][0]:
                kind, level = "search", len((a[m] if m < len(a) else b[m])[0])
                break
            if a[m][1] != b[m][1]:
                kind, level = "test", len(a[m][0])
                break
        rows.append(dict(i=pair[0], j=pair[1], kind=kind, level=level, edge_a=not any(acc for _, acc in a),
                         edge_b=not any(acc for _, acc in b)))
    return pd.DataFrame(rows)


def auc(score: np.ndarray, label: np.ndarray) -> float:
    """Area under the ROC curve (ties count one half); nan if only one class is present."""
    from scipy.stats import rankdata
    label = np.asarray(label, bool)
    n1, n0 = label.sum(), (~label).sum()
    if not n1 or not n0:
        return np.nan
    return float((rankdata(score)[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
