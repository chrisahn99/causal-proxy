"""Tests for the graph-corpus pipeline (cei_ivae.failure_modes). Fast settings only."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from cei_ivae.data import make_toy_microbiome
from cei_ivae.failure_modes import (CorpusStore, DatasetSpec, GridSpec, collect_specs, design_points, load_dataset,
                                    load_graph, rebuild_ledger, resolve_latent_dim, resolve_max_k, resolve_roles,
                                    run_grid, run_id)
from cei_ivae.failure_modes.strategies import (ScoreBook, expand_aux_strategies, resolve_aux, score_hetero,
                                               validate_aux_strategy)

TINY = {"model": {"hidden_dim": 8, "n_layers": 2}, "training": {"epochs": 3, "early_stopping_patience": 0}}


@pytest.fixture(scope="module")
def csv_path(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    toy = make_toy_microbiome(n_samples=400, n_microbes=6, n_hidden=2, hidden_children=3, seed=0)
    toy.df.to_csv(d / "toy.csv", index=False)
    return d / "toy.csv"


def tiny_grid(**kw):
    base = dict(name="t", aux=["none", "top1:hetero"], latent_dim=["fixed:2"], ivae=["tiny"],
                pc={"alpha": [0.01, 0.05]}, ivae_presets={"tiny": TINY}, probe=TINY)
    base.update(kw)
    return GridSpec.from_dict(base)


# -- datasets ------------------------------------------------------------------------
def test_auto_roles(csv_path):
    df = pd.read_csv(csv_path)
    id_col, obs, aux, src = resolve_roles(df, DatasetSpec(path=str(csv_path)))
    assert id_col == "sample_id" and src == "auto"
    assert set(aux) == {"age_group", "diet", "sex"}          # low-cardinality / non-numeric
    assert "age" in obs and all(c.startswith("taxon_") or c == "age" for c in obs)


def test_explicit_roles(csv_path):
    df = pd.read_csv(csv_path)
    _, obs, aux, src = resolve_roles(df, DatasetSpec(path=str(csv_path), aux_candidates=["age", "diet"],
                                                     observed_prefix="taxon_"))
    assert aux == ["age", "diet"] and all(c.startswith("taxon_") for c in obs) and src == "spec"


def test_sidecar_and_dataset_id(csv_path):
    side = csv_path.with_suffix(".yaml")
    side.write_text(yaml.safe_dump({"aux_candidates": ["age", "diet", "sex", "age_group"], "name": "renamed"}))
    try:
        [spec] = collect_specs([str(csv_path)])
        ds = load_dataset(spec)
        assert ds.dataset_id.startswith("renamed-") and len(ds.dataset_id.split("-")[-1]) == 8
        assert ds.aux_types["age"] == "continuous" and ds.aux_types["diet"] == "categorical"
        assert "n_over_p" in ds.descriptors
    finally:
        side.unlink()


# -- strategies ----------------------------------------------------------------------
def test_aux_strategy_parsing():
    for s in ["none", "all", "col:a+b", "top2:mi", "bottom1:hetero", "random3", "top1:elbo"]:
        validate_aux_strategy(s)
    with pytest.raises(ValueError):
        validate_aux_strategy("top1:banana")
    assert expand_aux_strategies(["each", "all", "col:a"], ["a", "b"]) == ["col:a", "col:b", "all"]
    assert expand_aux_strategies(["all", "top1:mi"], []) == ["none"]


def test_hetero_score_detects_variance_modulation():
    rng = np.random.default_rng(0)
    lab = np.repeat([0, 1, 2], 500)
    X_mod = rng.normal(size=(1500, 3)) * np.array([0.3, 1.0, 3.0])[lab][:, None]
    X_flat = rng.normal(size=(1500, 3))
    assert score_hetero(X_mod, lab) > 5 * score_hetero(X_flat, lab)


def test_resolve_aux_picks_informative(csv_path):
    ds = load_dataset(DatasetSpec(path=str(csv_path), aux_candidates=["age_group", "diet", "sex"]))
    book = ScoreBook(ds)
    top, det = resolve_aux("top1:hetero", book, seed=0)
    bottom, _ = resolve_aux("bottom1:hetero", book, seed=0)
    assert top != bottom and "scores" in det
    assert resolve_aux("random2", book, 1)[0] == resolve_aux("random2", book, 1)[0]   # seeded


def test_latent_dim_strategies():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3)) @ rng.normal(size=(3, 8)) + 0.1 * rng.normal(size=(500, 8))
    assert resolve_latent_dim("fixed:20", X)[0] == 7                         # clipped to p-1
    assert resolve_latent_dim("kaiser", X)[0] <= 3
    assert resolve_latent_dim("pca:0.95", X)[0] == 3
    k, info = resolve_latent_dim("elbo:1-4", X, probe_elbo=lambda k: {1: 10, 2: 5, 3: 4.0, 4: 3.99}[k])
    assert k == 3 and info["tol"] == 0.01                                    # parsimonious rule
    k, _ = resolve_latent_dim("active:5", X, probe_active=lambda kmax: np.array([1, 0.5, 0.01, 0, 2]))
    assert k == 3
    assert resolve_max_k("auto", 10) is None and resolve_max_k("auto", 40) == 3 and resolve_max_k(4, 100) == 4


# -- grid ----------------------------------------------------------------------------------
def test_designs():
    g = tiny_grid(latent_dim=["fixed:1", "fixed:2", "fixed:3"], seeds=[0, 1])
    fact = design_points(g, ["none", "all"])
    assert len(fact) == 2 * 3 * 2 * 2
    g.design = "ofat"
    assert len(design_points(g, ["none", "all"])) == 1 + 1 + 2 + 1 + 1
    g.design = "random:5"
    assert len(design_points(g, ["none", "all"])) == 5


def test_run_id_is_deterministic_and_content_based():
    g = tiny_grid()
    rs = design_points(g, ["none"])[0]
    assert run_id("d-1", rs, g) == run_id("d-1", rs, g)
    assert run_id("d-1", rs, g) != run_id("d-2", rs, g)
    g2 = tiny_grid(ivae_presets={"tiny": {**TINY, "model": {"hidden_dim": 9}}})
    assert run_id("d-1", rs, g) != run_id("d-1", rs, g2)                    # preset content matters


def test_bad_grid_raises():
    with pytest.raises(ValueError):
        GridSpec.from_dict({"aux": ["all"], "ivae": ["does_not_exist"]})
    with pytest.raises(ValueError):
        GridSpec.from_dict({"latent_dim": ["magic"]})


# -- end to end ----------------------------------------------------------------------------
def test_run_grid_end_to_end(csv_path, tmp_path):
    spec = DatasetSpec(path=str(csv_path), aux_candidates=["age_group", "diet", "sex"], observed_prefix="taxon_")
    grid = tiny_grid(latent_dim=["fixed:2", "elbo:1-2", "kaiser"])
    out = tmp_path / "corpus"
    res = run_grid([spec], grid, str(out), verbose=False)
    assert (res.status == "ok").all() and len(res) == 2 * 3 * 2

    store = CorpusStore(out)
    led = store.ledger()
    assert len(led) == len(res) and set(led.status) == {"ok"}
    run_dir = out / led.run_dir.iloc[0]
    meta = json.loads((run_dir / "meta.json").read_text())
    for key in ["config", "resolved", "diagnostics", "graph", "software", "dataset", "grid"]:
        assert key in meta
    g = load_graph(run_dir)
    assert {n for n in g.names if n.startswith("z")} == set(meta["resolved"]["latent_names"])
    obs = load_graph(run_dir, observed_only=True)
    assert len(obs.names) == meta["dataset"]["n_observed"]
    # tiers: no observed -> latent edge
    lat = set(meta["resolved"]["latent_names"])
    assert not any(a not in lat and b in lat and k == "->" for a, b, k in g.edges())
    assert len(list((out / "datasets").glob("*.json"))) == 1 and len(list((out / "grids").glob("*.yaml"))) == 1

    # resume: nothing new to run
    res2 = run_grid([spec], grid, str(out), verbose=False)
    assert (res2.status == "skipped").all()
    # ledger can be rebuilt from metadata
    assert len(rebuild_ledger(out)) == len(res)


def test_failures_are_recorded(csv_path, tmp_path):
    spec = DatasetSpec(path=str(csv_path), aux_candidates=["age_group"], observed_prefix="taxon_")
    grid = tiny_grid(aux=["all"], pc={"alpha": [0.01], "indep_test": ["not_a_test"]})
    res = run_grid([spec], grid, str(tmp_path / "c"), verbose=False)
    assert (res.status == "failed").all()
    led = CorpusStore(tmp_path / "c").ledger()
    assert led.status.eq("failed").all() and led.error.str.len().gt(0).all()


def test_sharding_partitions_runs(csv_path, tmp_path):
    spec = DatasetSpec(path=str(csv_path), aux_candidates=["age_group", "diet"], observed_prefix="taxon_")
    grid = tiny_grid(aux=["none", "all", "each"])
    parts = [run_grid([spec], grid, str(tmp_path / "s"), dry_run=True, shard=(i, 3), verbose=False) for i in range(3)]
    full = run_grid([spec], grid, str(tmp_path / "s"), dry_run=True, verbose=False)
    ids = [set(p.run_id) for p in parts]
    assert set().union(*ids) == set(full.run_id) and sum(map(len, ids)) == len(full)


# ----------------------------------------------------------------------------
# Evaluation against ground truth (failure-mode study)
# ----------------------------------------------------------------------------
def test_truth_and_graph_scores(tmp_path):
    from cei_ivae.data import make_toy_microbiome
    from cei_ivae.failure_modes.evaluate import Truth, graph_scores, latent_scores

    toy = make_toy_microbiome(n_samples=300, n_microbes=8, n_hidden=2, hidden_children=4, seed=3)
    toy.save(tmp_path, "t")
    truth = Truth(tmp_path / "t_ground_truth.npz")
    # perfect graph
    s = graph_scores(truth, truth.dag)
    assert s["skel_f1"] == 1.0 and s["shd"] == 0 and s["orient_acc"] == 1.0
    # fully connected undirected graph: every confounded pair is a spurious edge
    full = 1 - np.eye(8, dtype=int)
    s = graph_scores(truth, full)
    assert s["skel_recall"] == 1.0
    assert s["spurious_confounded"] == s["n_confounded_pairs"] == len(toy.spurious_pairs())
    assert s["orient_undirected"] == s["n_true_edges"]
    # alignment on a permuted subset keeps the edges
    names = truth.names[::-1][:6]
    t2 = truth.align(names)
    assert graph_scores(t2, t2.dag)["skel_f1"] == 1.0
    # latent scores: the true H gives MCC 1
    names_all = ["H1", "H2"] + truth.names
    A = np.zeros((10, 10), dtype=int)
    for k in range(2):
        for j in np.flatnonzero(truth.hidden_map[k]):
            A[k, 2 + j] = 1
    ls = latent_scores(truth, truth.H, A, ["H1", "H2"], names_all)
    assert ls["mcc"] > 0.999 and ls["footprint_f1"] == 1.0


def test_toy_new_options_and_defaults():
    from cei_ivae.data import make_toy_microbiome
    a = make_toy_microbiome(n_samples=200, seed=1)
    b = make_toy_microbiome(n_samples=200, seed=1, hidden_strength=1.0, output="continuous")
    assert np.allclose(a.df.filter(like="taxon").to_numpy(), b.df.filter(like="taxon").to_numpy())
    c = make_toy_microbiome(n_samples=200, seed=1, output="compositional", seq_depth=1000,
                            hidden_mechanism="nonlinear", noise_dist="laplace")
    counts = c.df.filter(like="taxon").to_numpy()
    assert np.allclose(counts.sum(1), 1000) and (counts >= 0).all()
