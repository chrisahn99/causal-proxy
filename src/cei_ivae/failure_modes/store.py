"""
On-disk layout of the **graph corpus** and the **ledger**.

::

    <root>/
    ├── ledger.csv                         one row per run (append-only, file-locked)
    ├── datasets/<dataset_id>.json         roles, descriptors, candidate scores, file hash
    ├── grids/<grid_name>-<hash>.yaml      exact copy of every grid that was run
    └── graphs/<dataset_id>/<run_id>/
        ├── meta.json                      everything needed to reproduce / analyse the run
        ├── graph.json                     nodes (+ kind) and edges (+ type): canonical format
        ├── adjacency.csv                  labelled adjacency matrix (pandas / R friendly)
        └── latents.npz                    (optional) latents of every sample

Graph format (``graph.json``, ``"format": "cpdag-v1"``)::

    {"nodes": [{"name": "taxon_01", "kind": "observed"}, {"name": "z1", "kind": "latent"}, ...],
     "edges": [{"source": "z1", "target": "taxon_03", "type": "->"},
               {"source": "taxon_01", "target": "taxon_06", "type": "--"}, ...]}

``"->"`` is a directed edge, ``"--"`` an edge PC could not orient (CPDAG).
``adjacency.csv`` uses ``A[i, j] = 1, A[j, i] = 0`` for ``i -> j`` and
``A[i, j] = A[j, i] = 1`` for ``i -- j``. Use :func:`load_graph` to read a run
back as a :class:`~cei_ivae.causal.CausalGraph`.

The ledger can always be regenerated from the ``meta.json`` files
(:func:`rebuild_ledger`), so it is safe to delete or to merge corpora by copying
run folders.
"""

from __future__ import annotations

import csv
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np
import pandas as pd

from ..causal import CausalGraph
from ..utils import save_json

LEDGER_COLUMNS = [
    "run_id", "status", "created_at", "grid", "dataset_id", "dataset_name", "n_samples", "n_observed",
    "aux_strategy", "aux_columns", "aux_dim", "latent_strategy", "latent_dim", "ivae_preset", "seed",
    "alpha", "indep_test", "use_tiers", "max_k_setting", "max_k",
    "n_edges_observed", "n_edges_latent", "n_directed", "n_undirected",
    "val_neg_elbo", "active_units", "train_s", "pc_s", "run_dir", "error", "u_node",
]


class CorpusStore:
    """Read / write access to a graph-corpus directory."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        for sub in ("datasets", "grids", "graphs"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.root / "ledger.csv"

    # -- paths ---------------------------------------------------------------------
    def run_dir(self, dataset_id: str, run_id: str) -> Path:
        return self.root / "graphs" / dataset_id / run_id

    def is_done(self, dataset_id: str, run_id: str) -> bool:
        m = self.run_dir(dataset_id, run_id) / "meta.json"
        if not m.exists():
            return False
        try:
            return json.loads(m.read_text()).get("status") == "ok"
        except json.JSONDecodeError:
            return False

    # -- writing ---------------------------------------------------------------------
    def save_dataset_card(self, dataset_id: str, card: dict) -> Path:
        path = self.root / "datasets" / f"{dataset_id}.json"
        save_json(card, path)
        return path

    def save_grid(self, grid_dict: dict, name: str, digest: str) -> Path:
        import yaml
        path = self.root / "grids" / f"{name}-{digest}.yaml"
        if not path.exists():
            path.write_text(yaml.safe_dump(grid_dict, sort_keys=False))
        return path

    def save_run(self, dataset_id: str, run_id: str, meta: dict, graph: Optional[CausalGraph] = None,
                 node_kinds: Optional[Dict[str, str]] = None, latents: Optional[np.ndarray] = None) -> Path:
        """Write one run folder and append its ledger row."""
        d = self.run_dir(dataset_id, run_id)
        d.mkdir(parents=True, exist_ok=True)
        if graph is not None:
            files = write_graph(graph, d, node_kinds or {})
            meta.setdefault("graph", {})["files"] = files
        if latents is not None:
            np.savez_compressed(d / "latents.npz", Z=latents)
        meta["run_dir"] = str(d.relative_to(self.root))
        save_json(meta, d / "meta.json")
        self.append_ledger(ledger_row(meta))
        return d

    def append_ledger(self, row: dict) -> None:
        with _locked(self.root / ".ledger.lock"):
            new = not self.ledger_path.exists()
            fields = LEDGER_COLUMNS
            if not new:                                 # keep the header of an existing ledger (older schema)
                with open(self.ledger_path, newline="") as f:
                    header = next(csv.reader(f), None)
                fields = header or LEDGER_COLUMNS
            with open(self.ledger_path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                if new:
                    w.writeheader()
                w.writerow(row)

    # -- reading ---------------------------------------------------------------------
    def iter_meta(self) -> Iterator[dict]:
        for m in sorted((self.root / "graphs").glob("*/*/meta.json")):
            yield json.loads(m.read_text())

    def ledger(self, latest_only: bool = True) -> pd.DataFrame:
        """The ledger as a DataFrame (by default the last row per run id)."""
        if not self.ledger_path.exists():
            return pd.DataFrame(columns=LEDGER_COLUMNS)
        df = pd.read_csv(self.ledger_path)
        return df.drop_duplicates("run_id", keep="last").reset_index(drop=True) if latest_only else df


def rebuild_ledger(root: str | Path) -> pd.DataFrame:
    """Regenerate ``ledger.csv`` from all ``meta.json`` files (e.g. after merging corpora)."""
    store = CorpusStore(root)
    rows = [ledger_row(m) for m in store.iter_meta()]
    df = pd.DataFrame(rows, columns=LEDGER_COLUMNS)
    with _locked(store.root / ".ledger.lock"):
        df.to_csv(store.ledger_path, index=False)
    return df


def ledger_row(meta: dict) -> dict:
    """Flatten a ``meta.json`` dict into one ledger row."""
    cfg, res = meta.get("config", {}), meta.get("resolved", {})
    ds, g = meta.get("dataset", {}), meta.get("graph", {})
    diag = meta.get("diagnostics", {}).get("ivae", {})
    t = meta.get("timing", {})
    return dict(
        run_id=meta.get("run_id"), status=meta.get("status"), created_at=meta.get("created_at"),
        grid=meta.get("grid", {}).get("name"), dataset_id=ds.get("id"), dataset_name=ds.get("name"),
        n_samples=ds.get("n_samples"), n_observed=ds.get("n_observed"),
        aux_strategy=cfg.get("aux"), aux_columns="+".join(res.get("aux_columns", []) or []),
        aux_dim=res.get("aux_dim"), latent_strategy=cfg.get("latent_dim"), latent_dim=res.get("latent_dim"),
        ivae_preset=cfg.get("ivae"), seed=cfg.get("seed"), alpha=cfg.get("alpha"),
        indep_test=cfg.get("indep_test"), use_tiers=cfg.get("use_tiers"), max_k_setting=cfg.get("max_k"),
        max_k=res.get("max_k"), n_edges_observed=g.get("n_edges_observed"), n_edges_latent=g.get("n_edges_latent"),
        n_directed=g.get("n_directed"), n_undirected=g.get("n_undirected"),
        val_neg_elbo=diag.get("best_val_neg_elbo"), active_units=diag.get("active_units"),
        train_s=t.get("train_s"), pc_s=t.get("pc_s"), run_dir=meta.get("run_dir"),
        error=(meta.get("error") or "")[:300], u_node=bool(cfg.get("u_node", False)),
    )


# ----------------------------------------------------------------------------
# Graph (de)serialisation
# ----------------------------------------------------------------------------
def graph_summary(graph: CausalGraph, node_kinds: Dict[str, str]) -> dict:
    """Edge counts by type and by endpoint kind."""
    edges = graph.edges()
    obs = lambda n: node_kinds.get(n, "observed") == "observed"  # noqa: E731
    ctx = lambda n: node_kinds.get(n) == "context"  # noqa: E731   (u as a PC node)
    return dict(
        n_nodes=len(graph.names), n_edges=len(edges),
        n_edges_observed=sum(obs(a) and obs(b) for a, b, _ in edges),
        n_edges_latent=sum(((not obs(a)) or (not obs(b))) and not (ctx(a) or ctx(b)) for a, b, _ in edges),
        n_edges_context=sum(ctx(a) or ctx(b) for a, b, _ in edges),
        n_directed=sum(k == "->" for _, _, k in edges), n_undirected=sum(k == "--" for _, _, k in edges),
    )


def write_graph(graph: CausalGraph, directory: Path, node_kinds: Dict[str, str]) -> List[str]:
    nodes = [{"name": n, "kind": node_kinds.get(n, "observed")} for n in graph.names]
    edges = [{"source": a, "target": b, "type": k} for a, b, k in graph.edges()]
    save_json({"format": "cpdag-v1",
               "adjacency_convention": "A[i,j]=1,A[j,i]=0: i->j ; A[i,j]=A[j,i]=1: i--j",
               "nodes": nodes, "edges": edges}, directory / "graph.json")
    pd.DataFrame(graph.adj, index=graph.names, columns=graph.names).to_csv(directory / "adjacency.csv")
    return ["graph.json", "adjacency.csv"]


def load_graph(run_dir: str | Path, observed_only: bool = False) -> CausalGraph:
    """Read ``graph.json`` back into a :class:`CausalGraph` (optionally only observed nodes)."""
    g = json.loads((Path(run_dir) / "graph.json").read_text())
    names = [n["name"] for n in g["nodes"]]
    pos = {n: i for i, n in enumerate(names)}
    A = np.zeros((len(names), len(names)), dtype=int)
    for e in g["edges"]:
        i, j = pos[e["source"]], pos[e["target"]]
        A[i, j] = 1
        if e["type"] == "--":
            A[j, i] = 1
    cg = CausalGraph(A, names)
    if observed_only:
        cg = cg.subgraph([n["name"] for n in g["nodes"] if n["kind"] == "observed"])
    return cg


# ----------------------------------------------------------------------------
# Inter-process lock for the ledger (several teammates / cluster jobs at once)
# ----------------------------------------------------------------------------
@contextmanager
def _locked(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:  # Windows: no fcntl; use msvcrt byte-range locks (parallel workers lost ledger rows)
        fcntl = None
    msvcrt = None
    if fcntl is None:
        try:
            import msvcrt
        except ImportError:
            msvcrt = None
    with open(lock_path, "a+") as fh:
        if fcntl:
            fcntl.flock(fh, fcntl.LOCK_EX)
        elif msvcrt:
            import time
            fh.seek(0)
            while True:
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.02)
        try:
            yield
        finally:
            if fcntl:
                fcntl.flock(fh, fcntl.LOCK_UN)
            elif msvcrt:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
