"""
External benchmark datasets with a known causal graph (Marcos's batch: B01, G01, G04, ...).

sources    registry of archives (URL, reference type) and download
loaders    archive readers -> BenchmarkGraph (data + reference DAG, A[i, j] = 1 iff i -> j)
build      write a BenchmarkGraph (optionally with masked nodes) in the cei_ivae.synthetic truth format
evaluate   CPDAG-aware orientation scores and an adjacency-convention check on the data

Scoring itself reuses :mod:`cei_ivae.synthetic.evaluate` (Truth, graph_scores, baselines).
"""

from .build import dataset_name, eligible_roots, root_mask_sets, write_dataset
from .evaluate import convention_check, cpdag_scores, dag_to_cpdag, root_dependence
from .loaders import BenchmarkGraph, iter_benchmark, load_csuite, load_grandag
from .sources import SOURCES, archive_info, fetch

__all__ = [
    "SOURCES", "fetch", "archive_info", "BenchmarkGraph", "iter_benchmark", "load_grandag", "load_csuite",
    "write_dataset", "dataset_name", "eligible_roots", "root_mask_sets",
    "dag_to_cpdag", "cpdag_scores", "convention_check", "root_dependence",
]
