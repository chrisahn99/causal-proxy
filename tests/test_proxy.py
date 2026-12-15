"""Tests of the learned-confounder-proxy study tools (cei_ivae.proxy)."""
import numpy as np
import pytest

from cei_ivae.proxy import (CITester, ProxyDataConfig, ProxySpec, build_proxy, expand_jobs, load_config,
                            make_dataset, nodes_learner, orient, pc_always, resolve_k, run_sweep,
                            x_graph_metrics)
from cei_ivae.proxy.analysis import add_gain, load_runs, predictive_validity
from cei_ivae.proxy.diagnostics import DIAGNOSTICS
from cei_ivae.proxy.metrics import leakage, proxy_metrics


@pytest.fixture(scope="module")
def world():
    return make_dataset(ProxyDataConfig(n_samples=2000, n_observed=10, hidden_children=4), seed=0)


def test_generator_roles_and_reproducibility():
    for role in ("A", "B", "C", "D", "E", "xfunc", "irrelevant"):
        ds = make_dataset(ProxyDataConfig(n_samples=400, n_observed=8, hidden_children=3, u_role=role), seed=1)
        assert ds.X.shape == (400, 8) and ds.U.shape[0] == 400 and ds.H.shape == (400, 3)
        assert np.allclose(ds.U.sum(1), 1)
    a = make_dataset(ProxyDataConfig(n_samples=300), seed=4)
    b = make_dataset(ProxyDataConfig(n_samples=300), seed=4)
    assert np.allclose(a.X, b.X) and a.dataset_id == b.dataset_id
    # role E: H is almost a function of u
    ds = make_dataset(ProxyDataConfig(n_samples=2000, u_role="E"), seed=0)
    within = np.mean([ds.H[ds.u == lv].var(0).mean() for lv in np.unique(ds.u)])
    assert within < 0.05
    # variance-only modulation: (almost) no linear u-H association
    ds = make_dataset(ProxyDataConfig(n_samples=5000, modulation="variance"), seed=0)
    means = np.array([ds.H[ds.u == lv].mean(0) for lv in np.unique(ds.u)])
    assert np.abs(means).max() < 0.2
    assert not ProxyDataConfig(n_observed=5, hidden_children=8).is_valid()


def test_resolve_k():
    assert resolve_k("q", 3, 20) == 3 and resolve_k("q+2", 3, 20) == 5 and resolve_k("q-1", 3, 20) == 2
    assert resolve_k(4, 3, 20) == 4 and resolve_k("q-5", 3, 20) == 1


def test_fisher_block_matches_partial_correlation(world):
    """Fisher-z with an always-conditioned block = partial correlation given [X_S, Z]."""
    prov = build_proxy(ProxySpec(kind="oracle"), world.X, world.U, world.H)
    t = CITester(world.X, prov)
    from scipy.stats import norm
    X, Z = world.X, world.H
    i, j, S = 0, 3, [5]
    W = np.column_stack([X[:, S], Z, np.ones(len(X))])
    ri = X[:, i] - W @ np.linalg.lstsq(W, X[:, i], rcond=None)[0]
    rj = X[:, j] - W @ np.linalg.lstsq(W, X[:, j], rcond=None)[0]
    r = np.corrcoef(ri, rj)[0, 1]
    p = 2 * (1 - norm.cdf(abs(np.sqrt(len(X) - 1 - 3 - 3) * np.arctanh(r))))
    assert abs(t.test_pair(i, j, S) - p) < 1e-6


def test_oracle_beats_naive_and_lpo_excludes_pair(world):
    naive = pc_always(CITester(world.X, None), alpha=0.01)
    orc = pc_always(CITester(world.X, build_proxy(ProxySpec(kind="oracle"), world.X, world.U, world.H)), alpha=0.01)
    assert x_graph_metrics(world.truth, orc)["proj_f1"] >= x_graph_metrics(world.truth, naive)["proj_f1"]
    assert x_graph_metrics(world.truth, orc)["spurious_confounded"] == 0
    # pc_always without a proxy agrees with causal-learn PC on X
    cl = nodes_learner("pc_nodes", world.X, np.zeros((len(world.X), 0)), alpha=0.01, max_k=3)
    assert np.array_equal((naive.adj + naive.adj.T) > 0, (cl.adj + cl.adj.T) > 0)
    # leave-pair-out: the block for (i, j) does not change when X_i, X_j change
    prov = build_proxy(ProxySpec(kind="pca", encoder="lpo_exact"), world.X, world.U, world.H)
    Z1 = prov.get(prov.pair_key(1, 2))
    X2 = world.X.copy()
    X2[:, [1, 2]] = np.random.default_rng(0).standard_normal((len(X2), 2))
    prov2 = build_proxy(ProxySpec(kind="pca", encoder="lpo_exact"), X2, world.U, world.H)
    assert np.allclose(Z1, prov2.get(prov2.pair_key(1, 2)))
    lk_in = leakage(world.truth, world.X, build_proxy(ProxySpec(kind="pca"), world.X, world.U, world.H))
    lk_lpo = leakage(world.truth, world.X, prov)
    assert lk_lpo["leak_edges"] < lk_in["leak_edges"]


def test_blocks_keys_and_transforms(world):
    prov = build_proxy(ProxySpec(kind="xproj", encoder="lpo_blocks", blocks=3), world.X, world.U, world.H)
    assert len(prov.all_keys()) == 3 + 3
    for i, j in [(0, 1), (2, 7)]:
        key = prov.pair_key(i, j)
        assert i in key and j in key
    # rotation leaves Fisher-z block tests unchanged (affine invariance)
    base = build_proxy(ProxySpec(kind="oracle"), world.X, world.U, world.H)
    rot = build_proxy(ProxySpec(kind="oracle", transform="rotate"), world.X, world.U, world.H)
    p1, p2 = CITester(world.X, base).test_pair(0, 4, [2]), CITester(world.X, rot).test_pair(0, 4, [2])
    assert abs(p1 - p2) < 1e-6
    pm = proxy_metrics(world.truth, rot)
    assert pm["span_r2"] > 0.99


def test_leave_neighbourhood_out(world):
    adj = (world.truth.D + world.truth.D.T) > 0
    prov = build_proxy(ProxySpec(kind="xproj", encoder="lno_true"), world.X, world.U, world.H, adjacency=adj)
    assert prov.pair_dependent
    for i, j in [(0, 1), (2, 7), (3, 9)]:
        key = prov.pair_key(i, j)
        nb = set(np.flatnonzero(adj[i])) | set(np.flatnonzero(adj[j]))
        assert {i, j} <= set(key)
        assert nb <= set(key) or set(key) == {i, j}          # neighbourhood excluded, or the fallback
    assert 0.0 <= prov.info["lno_fallback"] <= 1.0
    with pytest.raises(ValueError):
        build_proxy(ProxySpec(kind="xproj", encoder="lno_true"), world.X, world.U, world.H)
    with pytest.raises(ValueError):
        ProxySpec(kind="ivae", encoder="lno_est").validate()
    # the estimated version runs end to end, and its block for (i, j) ignores X_i and X_j
    est = build_proxy(ProxySpec(kind="pca", encoder="lno_est"), world.X, world.U, world.H)
    res = pc_always(CITester(world.X, est), alpha=0.01)
    assert res.adj.shape == (10, 10) and est.info["lno_mean_neighbours"] > 0
    key = est.pair_key(1, 2)
    assert 1 in key and 2 in key and est.get(key).shape == (len(world.X), est.k)


def test_noisy_oracle_r2(world):
    prov = build_proxy(ProxySpec(kind="noisy_oracle", r2=0.8), world.X, world.U, world.H, seed=3)
    assert abs(proxy_metrics(world.truth, prov)["span_r2"] - 0.8) < 0.05


def test_orient_vstructure():
    skel = np.zeros((3, 3), int)
    skel[0, 1] = skel[1, 0] = skel[1, 2] = skel[2, 1] = 1
    A = orient(skel, {(0, 2): ()})
    assert A[0, 1] == 1 and A[1, 0] == 0 and A[2, 1] == 1 and A[1, 2] == 0
    A = orient(skel, {(0, 2): (1,)})
    assert A[0, 1] == A[1, 0] == 1


def test_diagnostics_and_gcm(world):
    prov = build_proxy(ProxySpec(kind="pca"), world.X, world.U, world.H)
    out = {}
    for f in DIAGNOSTICS.values():
        out.update(f(world.X, world.U, world.u, prov))
    for key in ("spec_top1", "spec_excess_naive", "copy_r2_max", "fact_abs_corr", "ux_reject_rate"):
        assert key in out and np.isfinite(out[key])
    t = CITester(world.X, prov, method="gcm", max_samples=500)
    assert 0.0 <= t.test_pair(0, 1, [2]) <= 1.0 and 0.0 <= t.test_latent(0, 1, []) <= 1.0


def test_sweep_end_to_end(tmp_path):
    cfg = {
        "name": "t",
        "data": {"grid": {"u_role": ["A"]}, "fixed": {"n_samples": 400, "n_observed": 6, "n_hidden": 2,
                                                        "hidden_children": 3}, "seeds": 1},
        "proxies": [{"kind": "none"}, {"kind": "oracle"}, {"kind": "pca", "encoder": ["insample", "lpo_blocks"],
                                                           "blocks": 3},
                    {"kind": "ivae", "preset": "fast", "training": {"epochs": 3}}],
        "model_seeds": 1,
        "discovery": {"learner": ["pc_always", "pc_nodes"], "alpha": [0.05], "max_k": 2},
        "diagnostics": ["spectrum", "leakage", "edge_growth"],
    }
    assert len(expand_jobs(load_config(cfg))) == 5
    run_sweep(cfg, tmp_path, workers=1, verbose=False)
    df = load_runs(tmp_path)
    assert set(df.kind) == {"none", "oracle", "pca", "ivae"}
    assert not (tmp_path / "errors").exists() or not any((tmp_path / "errors").iterdir())
    assert (df[(df.kind == "pca") & (df.encoder == "lpo_blocks")].learner == "pc_always").all()
    g = add_gain(df, ["proj_f1"])
    assert np.allclose(g[g.kind == "none"].gain_proj_f1, 0)
    assert len(predictive_validity(g, ["spec_excess"], target="gain_proj_f1")) <= 1
    # resuming does nothing new
    run_sweep(cfg, tmp_path, workers=1, verbose=False)
    assert len(load_runs(tmp_path)) == len(df)
