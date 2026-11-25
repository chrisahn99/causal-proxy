"""u as a PC context node (CD-NOD style): discover(context=...), grid axis pc.u_node, ledger compatibility."""

import csv
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from cei_ivae.causal import CausalConfig, discover
from cei_ivae.failure_modes import GridSpec, RunSpec, design_points, run_grid, run_id
from cei_ivae.failure_modes.datasets import DatasetSpec
from cei_ivae.failure_modes.store import LEDGER_COLUMNS, CorpusStore


def _u_driven(n=3000, seed=0):
    """u (3 levels) shifts the mean of x1 and x2; x1 and x2 have no edge; x3 = x2 + noise."""
    rng = np.random.default_rng(seed)
    u = rng.integers(0, 3, n)
    x1 = 1.5 * u + rng.standard_normal(n)
    x2 = -1.5 * u + rng.standard_normal(n)
    x3 = x2 + rng.standard_normal(n)
    return u, np.column_stack([x1, x2, x3])


def test_context_node_explains_dependence_through_u():
    u, X = _u_driven()
    names = ["x1", "x2", "x3"]
    cfg = CausalConfig(alpha=0.01)
    naive = discover(X, names, mode="observed", config=cfg)
    assert naive.feature_graph.adj[0, 1] or naive.feature_graph.adj[1, 0]      # spurious x1 - x2
    res = discover(X, names, mode="observed", config=cfg, context=u, context_names=["u"])
    A, g = res.feature_graph.adj, res.graph
    assert not (A[0, 1] or A[1, 0])                                               # explained by u
    assert A[1, 2] or A[2, 1]                                                     # true edge kept
    ui = g.names.index("u")
    assert not any(g.adj[j, ui] and not g.adj[ui, j] for j in range(len(g.names)))  # nothing -> u
    assert res.feature_graph.names == names


def test_context_node_in_augmented_mode():
    u, X = _u_driven()
    Z = X[:, [0]] + 0.1 * np.random.default_rng(1).standard_normal((len(X), 1))
    res = discover(X, ["x1", "x2", "x3"], Z, ["z1"], mode="augmented", config=CausalConfig(alpha=0.01),
                   context=u, context_names=["u"])
    assert res.graph.names == ["u", "z1", "x1", "x2", "x3"]
    assert "x1" in res.latent_children["z1"]
    assert res.feature_graph.names == ["x1", "x2", "x3"]
    with pytest.raises(ValueError):
        discover(X, ["x1", "x2", "x3"], Z, ["z1"], mode="latent", context=u)


def test_grid_u_node_axis_and_backward_compatible_ids():
    g = GridSpec.from_dict({"aux": ["none", "col:env"], "latent_dim": ["fixed:1"], "pc": {"u_node": [False, True]}})
    pts = design_points(g, ["none", "col:env"])
    assert sorted((p.aux, p.u_node) for p in pts) == [("col:env", False), ("col:env", True), ("none", False)]
    rs = RunSpec(aux="none", latent_dim="fixed:1", ivae="base", alpha=0.01, indep_test="fisherz", use_tiers=True,
                 max_k="auto", seed=0)
    # id of a u_node=False run is computed exactly as before the axis existed
    spec_old = {k: v for k, v in rs.to_dict().items() if k != "u_node"}
    payload = dict(dataset="d", spec=spec_old, preset=g.presets()["base"], probe=None)
    old = hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:12]
    assert run_id("d", rs, g) == old
    rs_u = RunSpec(**{**rs.to_dict(), "aux": "col:env", "u_node": True})
    assert run_id("d", rs_u, g) != run_id("d", RunSpec(**{**rs_u.to_dict(), "u_node": False}), g)


def test_ledger_keeps_old_header(tmp_path):
    store = CorpusStore(tmp_path)
    old_cols = [c for c in LEDGER_COLUMNS if c != "u_node"]
    with open(store.ledger_path, "w", newline="") as f:
        csv.writer(f).writerow(old_cols)
    store.append_ledger({c: "x" for c in LEDGER_COLUMNS})
    df = pd.read_csv(store.ledger_path)
    assert list(df.columns) == old_cols and len(df) == 1


def _append_many(args):
    root, worker, n = args
    store = CorpusStore(root)
    for i in range(n):
        store.append_ledger({"run_id": f"w{worker}_{i}", "status": "ok"})


def test_ledger_appends_are_not_lost_under_concurrency(tmp_path):
    from multiprocessing import get_context
    with get_context("spawn").Pool(4) as pool:
        pool.map(_append_many, [(str(tmp_path), w, 150) for w in range(4)])
    df = pd.read_csv(CorpusStore(tmp_path).ledger_path)
    assert len(df) == 600 and df.run_id.nunique() == 600


def test_run_grid_with_u_node(tmp_path):
    u, X = _u_driven(n=600)
    df = pd.DataFrame(X, columns=["x1", "x2", "x3"])
    df["env"] = [f"e{v}" for v in u]
    path = tmp_path / "d.csv"
    df.to_csv(path, index=False)
    spec = DatasetSpec(path=str(path), name="d", observed=["x1", "x2", "x3"], aux_candidates=["env"])
    grid = GridSpec.from_dict({"aux": ["col:env"], "latent_dim": ["fixed:1"], "ivae": ["fast"],
                               "pc": {"u_node": [True]},
                               "ivae_presets": {"fast": {"model": {"hidden_dim": 8, "n_layers": 1},
                                                         "training": {"epochs": 5}}}})
    out = tmp_path / "out"
    run_grid([spec], grid, str(out), verbose=False)
    led = CorpusStore(out).ledger()
    assert (led.status == "ok").all() and led.u_node.astype(str).str.lower().eq("true").all()
    g = json.loads(next(out.glob("graphs/*/*/graph.json")).read_text())
    assert {"name": "u", "kind": "context"} in g["nodes"]
