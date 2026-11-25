"""
Readers for the benchmark archives. Each returns :class:`BenchmarkGraph` objects: one data matrix
and its reference graph, with the repo convention ``A[i, j] = 1`` iff ``i -> j``.

Archives are read in memory with ``allow_pickle=False`` (no code from a download is ever run).
"""

from __future__ import annotations

import io
import json
import re
import warnings
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional

import numpy as np
import pandas as pd

from ..synthetic.graphs import topological_order
from .sources import SOURCES, raw_path


@dataclass
class BenchmarkGraph:
    """One (data, reference graph) pair of a benchmark."""

    bench_id: str
    graph_id: int
    names: List[str]
    X: np.ndarray                       # (n, d), columns aligned with ``names``
    A: np.ndarray                       # (d, d) reference DAG, A[i, j] = 1 iff i -> j
    reference_type: str
    cpdag: Optional[np.ndarray] = None  # CPDAG shipped with the archive, if any (same convention)
    info: dict = field(default_factory=dict)
    extra: Optional[pd.DataFrame] = None  # per-sample columns that are not graph nodes (e.g. trajectory label)

    @property
    def tag(self) -> str:
        return f"{self.bench_id}__g{self.graph_id:02d}"

    def validate(self) -> None:
        n, d = self.X.shape
        assert len(self.names) == d == self.A.shape[0] == self.A.shape[1], (self.tag, self.X.shape, self.A.shape)
        assert len(set(self.names)) == d, f"{self.tag}: duplicate names"
        assert set(np.unique(self.A)) <= {0, 1}, f"{self.tag}: adjacency is not 0/1"
        assert not np.diag(self.A).any(), f"{self.tag}: self-loops"
        assert np.isfinite(self.X).all(), f"{self.tag}: non-finite data"
        if self.reference_type != "cyclic":
            topological_order(self.A)   # raises on a cycle
        if self.cpdag is not None:
            assert self.cpdag.shape == self.A.shape
        if self.extra is not None:
            assert len(self.extra) == n and not set(self.extra.columns) & set(self.names)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _member(z: zipfile.ZipFile, basename: str) -> str:
    hits = [m for m in z.namelist() if Path(m).name == basename]
    if len(hits) != 1:
        raise FileNotFoundError(f"{basename}: {len(hits)} matches in archive")
    return hits[0]


def _npy(z: zipfile.ZipFile, basename: str) -> np.ndarray:
    with warnings.catch_warnings():     # GraN-DAG files were written by Python 2: harmless header warning
        warnings.simplefilter("ignore", UserWarning)
        return np.load(io.BytesIO(z.read(_member(z, basename))), allow_pickle=False)


def _binary(M: np.ndarray) -> np.ndarray:
    return (np.asarray(M) != 0).astype(int)


# ----------------------------------------------------------------------------
# GraN-DAG archives (B01 SynTReN, G01 ER + Gaussian processes)
# ----------------------------------------------------------------------------
def grandag_graph_ids(z: zipfile.ZipFile) -> List[int]:
    ids = {int(m.group(1)) for n in z.namelist() if (m := re.fullmatch(r"DAG(\d+)\.npy", Path(n).name))}
    return sorted(ids)


def load_grandag(path: str | Path, bench_id: str, graph_id: int) -> BenchmarkGraph:
    """``dataN.npy`` (n x d), ``DAGN.npy`` and ``CPDAGN.npy`` (d x d) of a GraN-DAG archive.

    GraN-DAG stores ``A[i, j] = 1`` for ``i -> j`` (checked against the shipped CPDAGs and on the data
    in the tests and by ``scripts/prepare_benchmarks.py``). Columns are named ``x0 .. x{d-1}``.
    """
    with zipfile.ZipFile(path) as z:
        X = _npy(z, f"data{graph_id}.npy").astype(float)
        A = _binary(_npy(z, f"DAG{graph_id}.npy"))
        cp = _binary(_npy(z, f"CPDAG{graph_id}.npy"))
    names = [f"x{i}" for i in range(X.shape[1])]
    bg = BenchmarkGraph(bench_id, graph_id, names, X, A, SOURCES[bench_id].reference_type, cpdag=cp)
    bg.validate()
    return bg


# ----------------------------------------------------------------------------
# CSuite archives (G04)
# ----------------------------------------------------------------------------
def load_csuite(path: str | Path, bench_id: str, split: str = "train") -> BenchmarkGraph:
    """CSuite: header-less numeric ``<split>.csv``, ``adj_matrix.csv`` (``A[i, j] = 1`` iff ``i -> j``)
    and ``variables.json`` (column names, in order). Variables must be 1-d continuous."""
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read(_member(z, "variables.json")).decode())
        X = np.loadtxt(io.StringIO(z.read(_member(z, f"{split}.csv")).decode()), delimiter=",", ndmin=2)
        A = _binary(np.loadtxt(io.StringIO(z.read(_member(z, "adj_matrix.csv")).decode()), delimiter=",", ndmin=2))
    var = meta["variables"]
    groups = [v.get("group_name", v["name"]) for v in var]
    if len(set(groups)) != len(groups):
        raise ValueError("multi-dimensional CSuite variables are not supported")
    bad = [v["name"] for v in var if v.get("type") != "continuous"]
    if bad:
        raise ValueError(f"non-continuous CSuite variables: {bad}")
    bg = BenchmarkGraph(bench_id, 1, groups, X, A, SOURCES[bench_id].reference_type,
                        info=dict(split=split, n_metadata_variables=len(meta.get("metadata_variables", []))))
    bg.validate()
    return bg


# ----------------------------------------------------------------------------
# BEELINE / BoolODE (B09): cyclic reference
# ----------------------------------------------------------------------------
def load_beeline(folder: str | Path, bench_id: str) -> BenchmarkGraph:
    """``ExpressionData.csv`` (genes x cells, first column = gene) is transposed to cells x genes.
    ``GroundTruthNetwork.csv`` (Gene1, Gene2, Type) is deduplicated; self-loops are removed from the
    adjacency and counted in ``info``. ``PseudoTime.csv`` gives one column per trajectory; the trajectory
    of each cell (the non-missing column) is kept in ``extra`` with its pseudotime."""
    folder = Path(folder)
    expr = pd.read_csv(folder / "ExpressionData.csv", index_col=0)
    net = pd.read_csv(folder / "GroundTruthNetwork.csv")
    names = [str(g) for g in expr.index]
    X = expr.to_numpy(dtype=float).T
    links = net[["Gene1", "Gene2"]].drop_duplicates()
    missing = (set(links.Gene1) | set(links.Gene2)) - set(names)
    if missing:
        raise ValueError(f"genes of the network absent from the expression data: {sorted(missing)}")
    self_loops = links[links.Gene1 == links.Gene2]
    pos = {g: i for i, g in enumerate(names)}
    A = np.zeros((len(names), len(names)), dtype=int)
    for a, b in links[links.Gene1 != links.Gene2].itertuples(index=False):
        A[pos[a], pos[b]] = 1
    signs = net.groupby(["Gene1", "Gene2"]).Type.agg(lambda s: "".join(sorted(set(s))))
    info = dict(n_links=len(links), n_self_loops=len(self_loops),
                self_loop_genes=sorted(map(str, self_loops.Gene1)),
                n_two_cycles=int(((A == 1) & (A.T == 1)).sum() // 2),
                n_links_with_both_signs=int((signs.str.len() > 1).sum()))
    extra = None
    pt_file = folder / "PseudoTime.csv"
    if pt_file.exists():
        pt = pd.read_csv(pt_file, index_col=0).reindex(expr.columns)
        traj = pt.notna().idxmax(axis=1).where(pt.notna().any(axis=1))
        extra = pd.DataFrame({"trajectory": traj.fillna("none").to_numpy(),
                              "pseudotime": pt.max(axis=1).to_numpy()})
    bg = BenchmarkGraph(bench_id, 1, names, X, A, SOURCES[bench_id].reference_type, info=info, extra=extra)
    bg.validate()
    return bg


# ----------------------------------------------------------------------------
# Causal Chambers wind tunnel (P03): time series -> one sample per load regime
# ----------------------------------------------------------------------------
CHAMBER_EXPERIMENTS = {1: "random_loads_intake", 2: "random_loads_both"}


def regime_samples(df: pd.DataFrame, regime_cols: List[str], settle_rows: int = 10) -> pd.DataFrame:
    """One row per regime (maximal run of constant ``regime_cols``): the mean of its last ``settle_rows`` rows,
    when the sensors have settled. Regimes shorter than ``2 * settle_rows`` are dropped."""
    key = df[regime_cols].to_numpy()
    change = np.r_[True, (key[1:] != key[:-1]).any(axis=1)]
    rid = np.cumsum(change) - 1
    out = []
    for r in np.unique(rid):
        block = df[rid == r]
        if len(block) >= 2 * settle_rows:
            row = block.tail(settle_rows).mean(numeric_only=True)
            row["regime"], row["regime_rows"] = r, len(block)
            out.append(row)
    return pd.DataFrame(out).reset_index(drop=True)


def merge_identical_nodes(names: List[str], X: np.ndarray, A: np.ndarray):
    """Merge columns that are exact copies of an earlier column into one node named ``"a=b"`` whose parents
    and children are the union of both. Two identical variables violate faithfulness (conditioning on one
    makes the other constant), e.g. both fan loads driven by the same random draw. Returns
    ``(names, X, A, merged)`` with ``merged = {new_name: [a, b]}``."""
    names, A = list(names), A.copy()
    keep = list(range(len(names)))
    merged = {}
    for j in range(len(names)):
        for i in range(j):
            if i in keep and j in keep and np.array_equal(X[:, i], X[:, j]):
                A[i] |= A[j]
                A[:, i] |= A[:, j]
                A[i, i] = 0
                merged_name = f"{names[i]}={names[j]}"
                merged[merged_name] = [names[i], names[j]]
                names[i] = merged_name
                keep.remove(j)
                break
    A = A[np.ix_(keep, keep)]
    np.fill_diagonal(A, 0)
    return [names[k] for k in keep], X[:, keep], A, merged


def load_causal_chambers(zip_path: str | Path, adjacency_csv: str | Path, bench_id: str, graph_id: int,
                         settle_rows: int = 10) -> BenchmarkGraph:
    """Wind-tunnel experiment ``CHAMBER_EXPERIMENTS[graph_id]``, aggregated to one sample per load regime.
    Graph nodes = the adjacency's variables that vary in that experiment; the reference is the induced
    subgraph (the dropped variables are constant settings, so nothing is hidden by dropping them)."""
    name = CHAMBER_EXPERIMENTS[graph_id]
    adj = pd.read_csv(adjacency_csv, index_col=0)
    assert list(adj.index) == list(adj.columns)
    with zipfile.ZipFile(zip_path) as z:
        df = pd.read_csv(io.BytesIO(z.read(_member(z, f"{name}.csv"))))
    regime_cols = [c for c in ("load_in", "load_out") if df[c].nunique() > 1]
    agg = regime_samples(df, regime_cols, settle_rows)
    names = [c for c in adj.columns if agg[c].nunique() > 1]
    A = _binary(adj.loc[names, names].to_numpy())
    X = agg[names].to_numpy(dtype=float)
    names, X, A, merged = merge_identical_nodes(names, X, A)
    extra = pd.DataFrame({"regime": agg["regime"].astype(int).to_numpy(), "timestamp": agg["timestamp"].to_numpy()})
    info = dict(experiment=name, settle_rows=settle_rows, n_raw_rows=len(df), regime_cols=regime_cols,
                dropped_constant=[c for c in adj.columns if c not in agg or agg[c].nunique() <= 1],
                merged_identical=merged)
    bg = BenchmarkGraph(bench_id, graph_id, names, X, A, SOURCES[bench_id].reference_type, info=info, extra=extra)
    bg.validate()
    return bg


# ----------------------------------------------------------------------------
# dispatcher
# ----------------------------------------------------------------------------
def iter_benchmark(bench_id: str, raw_root: str | Path = "data/raw/benchmarks",
                   graph_ids: Optional[List[int]] = None) -> Iterator[BenchmarkGraph]:
    """All (data, graph) pairs of a downloaded benchmark (see :func:`cei_ivae.benchmarks.sources.fetch`)."""
    src = SOURCES[bench_id]
    path = raw_path(bench_id, raw_root)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run fetch({bench_id!r}) first")
    if src.family == "grandag":
        with zipfile.ZipFile(path) as z:
            ids = grandag_graph_ids(z)
        for g in (graph_ids or ids):
            yield load_grandag(path, bench_id, g)
    elif src.family == "csuite":
        yield load_csuite(path, bench_id)
    elif src.family == "beeline":
        yield load_beeline(path.parent, bench_id)
    elif src.family == "causal_chambers":
        adj = path.parent / src.extra_files[0][1]
        for g in (graph_ids or sorted(CHAMBER_EXPERIMENTS)):
            yield load_causal_chambers(path, adj, bench_id, g)
    else:
        raise ValueError(f"unknown family {src.family}")
