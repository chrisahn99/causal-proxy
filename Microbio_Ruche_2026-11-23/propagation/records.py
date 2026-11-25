"""Collect raw outputs from the project's PC wrapper, with a common schema."""

import gzip
import json
import math
import re
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from chris_src.causal.pc import run_pc
from chris_src.metrics import correlation_matrix, match_latents


def json_value(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def correlation(cov):
    sd = np.sqrt(np.diag(cov))
    if np.any(sd <= 0) or not np.isfinite(sd).all():
        raise ValueError("Variance nulle ou non finie.")
    return cov / np.outer(sd, sd)


def partial_corr(matrix, x, y, condition):
    """Signed partial correlation from a covariance or correlation matrix."""
    idx = [x, y, *condition]
    precision = np.linalg.inv(matrix[np.ix_(idx, idx)])
    return float(-precision[0, 1] / np.sqrt(precision[0, 0] * precision[1, 1]))


def recovery(truth, estimate):
    cc = correlation_matrix(truth, estimate)
    rows, cols = match_latents(truth, estimate)
    matched = cc[rows, cols]
    return dict(abs_corr=cc, true_index=rows, estimate_index=cols,
                matched_abs_corr=matched, mcc_matched=float(matched.mean()),
                n_true=truth.shape[1], n_estimate=estimate.shape[1])


def true_cpdag(dag, names):
    from causallearn.graph.Dag import Dag
    from causallearn.graph.GraphNode import GraphNode
    from causallearn.utils.DAG2CPDAG import dag2cpdag
    nodes = [GraphNode(n) for n in names]
    g = Dag(nodes)
    for parent, child in zip(*np.nonzero(dag)):
        g.add_directed_edge(nodes[parent], nodes[child])
    if not dag.any():
        return np.zeros_like(dag)
    return dag2cpdag(g).graph


def write_line(f, row):
    f.write(json.dumps(row, ensure_ascii=False, allow_nan=False, default=json_value,
                       separators=(",", ":")) + "\n")


class Records:
    def __init__(self, folder: Path):
        self.folder = folder
        self.stack = ExitStack()
        self.graph_count = self.repr_count = self.ci_count = self.failed_count = 0

    def __enter__(self):
        for name in ("worlds", "representations", "graphs"):
            f = self.stack.enter_context((self.folder / (name + ".jsonl")).open("w", encoding="utf-8"))
            setattr(self, name, f)
        self.tests = self.stack.enter_context(gzip.open(self.folder / "ci.jsonl.gz", "wt", encoding="utf-8"))
        return self

    def __exit__(self, *exc):
        self.stack.close()

    def world(self, world_id, **row):
        write_line(self.worlds, {"world_id": world_id, **row})

    def representation(self, repr_id, world_id, **row):
        write_line(self.representations, {"repr_id": repr_id, "world_id": world_id, **row})
        self.repr_count += 1

    def graph(self, repr_id, values, names, alpha, test_scale, target_size, probes=(),
              allow_degenerate=False):
        graph_id = f"{repr_id}__{test_scale}__a{alpha:g}"
        try:
            if np.any(np.ptp(values, axis=0) == 0):
                raise ValueError("constant column")
            g = run_pc(values, names, alpha=alpha, indep_test="fisherz", stable=True)
        except (ValueError, np.linalg.LinAlgError) as exc:
            if not allow_degenerate or not any(term in str(exc).lower() for term in ("singular", "constant column")):
                raise
            write_line(self.graphs, dict(graph_id=graph_id, repr_id=repr_id, n=len(values),
                       names=names, alpha=alpha, test_scale=test_scale,
                       status="degenerate_representation", message=str(exc)))
            self.failed_count += 1
            return
        raw = g.raw
        corr = np.corrcoef(values, rowvar=False)
        diagnostics = []
        for label, x, y, cond in probes:
            rho = partial_corr(corr, x, y, cond)
            clipped = np.clip(rho, -1 + np.finfo(float).eps, 1 - np.finfo(float).eps)
            statistic = math.sqrt(len(values) - len(cond) - 3) * math.atanh(clipped)
            diagnostics.append(dict(name=label, x=x, y=y, cond=cond,
                                    rho=rho, p_fisherz=math.erfc(abs(statistic) / math.sqrt(2))))
        # Store the endpoint matrix as returned. Chris also exposes a 0/1
        # adjacency, which merges conflicts with undirected edges.
        endpoints = np.asarray(raw.G.graph, dtype=int)
        cache = getattr(raw.test, "pvalue_cache", {})
        queries = []
        for key, p in cache.items():
            match = re.fullmatch(r"(\d+);(\d+)(?:\|([\d.]+))?", str(key))
            if match:
                x, y, cond = match.groups()
                queries.append([int(x), int(y), [int(i) for i in cond.split(".")] if cond else [], float(p)])
        if not queries:
            raise RuntimeError("Le cache des tests Fisher-Z de causal-learn ne contient aucune "
                               "requête lisible. Vérifier sa version avec le prévol.")
        queries.sort(key=lambda item: (item[0], item[1], len(item[2]), item[2]))
        write_line(self.tests, dict(graph_id=graph_id, queries=queries))
        write_line(self.graphs, dict(graph_id=graph_id, repr_id=repr_id, status="ok", n=len(values),
                   alpha=alpha, method="pc_stable_fisherz", test_scale=test_scale, names=names,
                   endpoint_matrix=endpoints, target_indices=list(range(target_size)),
                   sample_correlation=corr, probes=diagnostics, n_ci_unique=len(queries)))
        self.graph_count += 1
        self.ci_count += len(queries)
