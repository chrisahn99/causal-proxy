"""
Graph-corpus pipeline for the failure-mode study.

``datasets x configurations -> causal graphs (+ metadata) on disk + ledger``

Each configuration = iVAE on a chosen ``u`` and latent dimension, followed by PC
on [observed variables, latents]. All choices are expressed as reproducible
*strategies* (see :mod:`.strategies`) so that later analyses can relate graph
quality to heuristics, not to arbitrary picks.

Modules
-------
datasets    reading tables, auto-detecting column roles, dataset descriptors
strategies  auxiliary-variable / latent-dimension / PC-cap heuristics
grid        grid YAML, designs (factorial / ofat / random), run ids, iVAE presets
runner      resolution, cached training, PC, saving
store       folder layout, graph format, ledger
"""

from .datasets import DatasetSpec, LoadedDataset, collect_specs, describe_observed, load_dataset, resolve_roles
from .evaluate import Truth, evaluate_corpus, graph_scores
from .grid import BUILTIN_PRESETS, GridSpec, RunSpec, design_points, run_id
from .runner import plan_dataset, run_grid
from .store import CorpusStore, load_graph, rebuild_ledger
from .strategies import resolve_aux, resolve_latent_dim, resolve_max_k

__all__ = [
    "DatasetSpec", "LoadedDataset", "collect_specs", "describe_observed", "load_dataset", "resolve_roles",
    "BUILTIN_PRESETS", "GridSpec", "RunSpec", "design_points", "run_id",
    "plan_dataset", "run_grid", "CorpusStore", "load_graph", "rebuild_ledger",
    "resolve_aux", "resolve_latent_dim", "resolve_max_k", "Truth", "evaluate_corpus", "graph_scores",
]
