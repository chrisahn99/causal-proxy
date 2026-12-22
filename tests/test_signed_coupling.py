"""Tests of the signed-coupling tools (docs/SIGNED_COUPLING.md): interventions, decomposition, queries, linear worlds,
second measurement, corrections and the study runner. The analytic values are derived by hand in that document."""
import itertools

import numpy as np
import pytest

from cei_ivae.proxy import CITester, ProxyDataConfig, ProxySpec, build_proxy, make_dataset, pc_always
from cei_ivae.proxy.coupling import (BlockProvider, Coupler, hybrid, linear_posterior, materialise, polynomial_basis, schur,
                                     signed_decomposition, withheld_sets)
from cei_ivae.proxy.generator import second_measurement
from cei_ivae.proxy.linear_world import linear_world, pure_child_world
from cei_ivae.proxy.queries import (RecordingTester, auc, first_divergence, oracle_bank, replay, union_queries)
from cei_ivae.proxy.signed_study import cross_moment_departure, expand_study, load_tables, run_study


@pytest.fixture(scope="module")
def world():
    return make_dataset(ProxyDataConfig(n_samples=3000, n_eval=1500, n_observed=12, hidden_children=5), seed=1)


@pytest.mark.parametrize("encoder", ["insample", "lpo_exact"])
@pytest.mark.parametrize("t", [-1.0, -0.5, 0.0, 0.5])
def test_coupling_keeps_scores(world, encoder, t):
    ctx = world.U[:, 1:].astype(float)
    bp = materialise(build_proxy(ProxySpec(kind="pca", encoder=encoder), world.X, world.U, world.H))
    cpl = Coupler(world.X, world.H, ctx)
    for key in list(bp.blocks)[:4]:
        Z = bp.get(key)
        assert max(cpl.moment_errors(Z, cpl(Z, t), t, world.H).values()) < 1e-10
    assert np.allclose(cpl(Z, 1.0), Z)
    nl = Coupler(world.X, polynomial_basis(world.H), ctx)                    # nonlinear base: H is still in its span
    assert nl.D.shape[1] == 1 + 19 + ctx.shape[1]
    assert max(nl.moment_errors(Z, nl(Z, t), t, world.H).values()) < 1e-10


def test_leakage_matches_regression(world):
    cpl = Coupler(world.X, world.H)
    Z = build_proxy(ProxySpec(kind="pca"), world.X, world.U, world.H).get(())

    def r2(A):
        A = np.column_stack([np.ones(len(A)), A])
        return 1 - (Z - A @ np.linalg.lstsq(A, Z, rcond=None)[0]).var(0) / Z.var(0)
    want = np.mean(r2(np.column_stack([world.H, world.X[:, [2, 7]]])) - r2(world.H))
    assert np.isclose(cpl.leakage(Z, [(2, 7)])[0], want)


def test_counterexample_same_scores_opposite_decisions():
    """X1 = H + e1, X2 = H + e2, Z = H ± (e1 + e2 + sqrt(3) e3) / 2: rho = 0 or 8/17 at equal R^2 and leakage."""
    out = {}
    for t in (1, -1):
        M = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 0], [1, t / 2, t / 2, t * np.sqrt(3) / 2]])
        out[t] = signed_decomposition(M @ M.T, (0, 1), [2], [3])
    assert np.isclose(out[1]["rho_z"], 0) and np.isclose(out[-1]["rho_z"], 8 / 17)
    assert np.isclose(out[1]["rho_h"], 0)
    assert np.allclose(out[1]["signed"], -out[-1]["signed"])
    assert np.allclose(out[1]["squared"], out[-1]["squared"]) and np.allclose(out[1]["residual"], out[-1]["residual"])


def test_decomposition_sums_to_the_error():
    rng = np.random.default_rng(0)
    B = rng.standard_normal((9, 9))
    C = B @ B.T
    D = signed_decomposition(C, (0, 1), [2, 3], [4, 5, 6], [7, 8])
    assert np.allclose(D["cov_z"] - D["cov_h"], D["residual"] + D["signed"] + D["squared"])
    assert np.allclose(D["cov_z"], schur(C, [0, 1], [4, 5, 6, 7, 8]))


@pytest.mark.parametrize("c", [6, 10, 18])
def test_pure_child_opposite_biases(c):
    """Population: full input -1/(c-1), pair withheld +1/c (up to loading signs). Adding the posterior variance is
    exact for the full input, makes LPO worse, and the calibrated subtraction repairs LPO."""
    W = pure_child_world(c, 0)
    C = W.cov
    s = np.sign(C[0, c] * C[1, c])
    assert np.allclose(np.abs(C[:c, c]), np.sqrt(0.5))                      # unit signal-to-noise
    for key, want in (((), -1 / (c - 1)), ((0, 1), 1 / c)):
        keep = [i for i in range(c) if i not in key]
        b = np.linalg.solve(C[np.ix_(keep, keep)], C[keep, c])
        cross, v = C[:c][:, keep] @ b, C[keep, c] @ b
        rho = {}
        for arm, (cr, var) in dict(mean=(cross, v), variance=(cross, 1.0), calibrated=(
                np.where(np.isin(range(c), keep), cross, cross / v), 1.0)).items():
            R = C[:2, :2] - np.outer(cr[:2], cr[:2]) / var
            rho[arm] = s * R[0, 1] / np.sqrt(R[0, 0] * R[1, 1])
        assert np.isclose(rho["mean"], want) and np.isclose(rho["calibrated"], 0)
        if key:
            assert rho["variance"] > rho["mean"] > 0
        else:
            assert np.isclose(rho["variance"], 0)


def test_corrections_in_the_tester_match_the_population():
    W = pure_child_world(8, 3)
    X, H = W.sample(200_000, np.random.default_rng(0))
    Xr, Hr = W.sample(200_000, np.random.default_rng(1))
    s = np.sign(W.cov[0, 8] * W.cov[1, 8])
    full, lpo = linear_posterior(X, Xr, Hr), linear_posterior(X, Xr, Hr, "lpo_exact")

    def r(bp, corr="none"):
        return s * CITester(X, bp, correction=corr).partial_corr(0, 1)
    v = 6 / 7                                                               # variance of the LPO posterior mean
    tol = 0.01
    assert abs(r(full) + 1 / 7) < tol and abs(r(full, "naive")) < tol and abs(r(full.draw(0))) < tol
    assert abs(r(lpo) - 1 / 8) < tol and abs(r(lpo, "posterior")) < tol
    assert abs(r(lpo, "naive") - (1 - v * v) / (2 - v * v)) < tol
    pairs = [(0, 1), (2, 5)]
    assert cross_moment_departure(X, H, full, pairs) < 0.01
    assert abs(cross_moment_departure(X, H, lpo, pairs) - 1 / 7) < 0.02       # 1 - v
    # "half" removes exactly half of the projection
    t, b = CITester(X, full, correction="half"), full.get(())
    Xc, Zc = X - X.mean(0), b - b.mean(0)
    R = Xc.T @ Xc - 0.5 * Xc.T @ Zc @ np.linalg.solve(Zc.T @ Zc, Zc.T @ Xc)
    assert np.isclose(t.partial_corr(0, 1), R[0, 1] / np.sqrt(R[0, 0] * R[1, 1]))


def test_oracle_bank_is_correct_in_population():
    for seed in range(5):
        W = linear_world(d=12, q=2, children=6, degree=2.0, seed=seed)
        bank = oracle_bank(W.truth)
        assert len(bank) == 66 and (bank.truth_dep == (bank.cls == "T")).all()
        for i, j, S, dep in zip(bank.i, bank.j, bank.S, bank.truth_dep):
            R = schur(W.cov, (i, j), list(S) + [12, 13])
            rho = R[0, 1] / np.sqrt(R[0, 0] * R[1, 1])
            assert (abs(rho) > 1e-9) == dep


def test_recording_and_divergence(world):
    bp = materialise(build_proxy(ProxySpec(kind="pca"), world.X, world.U, world.H))
    cpl = Coupler(world.X, world.H)
    refl = bp.map(lambda k, Z: cpl(Z, -1.0))
    rec = [RecordingTester(CITester(world.X, b)) for b in (bp, refl)]
    adj = [pc_always(r, footprints=False, orient_edges=False).adj for r in rec]
    plain = pc_always(CITester(world.X, bp), footprints=False, orient_edges=False).adj
    assert (adj[0] == plain).all()                                          # recording does not change PC
    dv = first_divergence(rec[0].log, rec[1].log, 0.01)
    for r in dv.itertuples():
        assert (r.edge_a, r.edge_b) == (bool(adj[0][r.i, r.j]), bool(adj[1][r.i, r.j]))
        assert r.kind != "none" or r.edge_a == r.edge_b
    assert (dv[dv.level == 0].kind != "search").all()                       # both runs ask every S = {} query
    Q = union_queries(rec[0].log, rec[1].log)
    p = replay(CITester(world.X, bp), Q)
    assert all(np.isclose(p[m], rec[0].log[q]) for m, q in enumerate(Q) if q in rec[0].log)
    assert auc(np.array([0.1, 0.9, 0.8]), np.array([0, 1, 1])) == 1.0


@pytest.mark.parametrize("mechanism", ["linear", "mlp"])
def test_second_measurement(mechanism):
    c = ProxyDataConfig(n_samples=20000, n_eval=15000, n_observed=10, hidden_children=5, mechanism=mechanism)
    ds, X2 = make_dataset(c, 2), second_measurement(c, 2)
    assert np.allclose(make_dataset(c, 2).X, ds.X) and X2.shape == ds.X.shape    # first view untouched
    assert np.abs(np.corrcoef(ds.X.T) - np.corrcoef(X2.T)).max() < 0.05          # same law
    D = np.column_stack([np.ones(len(X2)), ds.H])
    roots = np.flatnonzero(ds.truth.D.sum(0) == 0)
    if mechanism == "linear":                              # given H, the two innovations of a source are independent
        r = [A - D @ np.linalg.lstsq(D, A, rcond=None)[0] for A in (ds.X[:, roots], X2[:, roots])]
        for m in range(len(roots)):
            assert abs(np.corrcoef(r[0][:, m], r[1][:, m])[0, 1]) < 0.04


def test_block_provider_roundtrip(tmp_path, world):
    bp = materialise(build_proxy(ProxySpec(kind="fa", encoder="lpo_blocks"), world.X, world.U, world.H))
    bp.save(tmp_path / "b.npz")
    b2 = BlockProvider.load(tmp_path / "b.npz")
    for i, j in itertools.combinations(range(12), 2):
        a, b = CITester(world.X, bp, correction="posterior"), CITester(world.X, b2, correction="posterior")
        assert a.test_pair(i, j) == b.test_pair(i, j)
        break
    assert b2.pair_keys == bp.pair_keys


def test_runner_resumes(tmp_path):
    cfg = dict(study="signed", seeds=[5, 6], proxies=[dict(kind="pca"), dict(kind="pca", encoder="lpo_exact")],
               fixed=dict(n_samples=1000, n_eval=400, n_observed=8, n_hidden=2, n_envs=3),
               data=[dict(hidden_children=[3, 4])])
    assert len(expand_study(cfg)) == 4 and len(expand_study(cfg, [9])) == 2
    assert run_study(cfg, tmp_path, seeds=[5], verbose=False) == 0
    assert run_study(cfg, tmp_path, verbose=False) == 0
    t = load_tables(tmp_path)
    assert set(t) == {"graphs", "bank", "replay", "divergence"} and t["graphs"].job_id.nunique() == 4
    with pytest.raises(ValueError):
        run_study({**cfg, "alpha": 0.05}, tmp_path, verbose=False)


def test_hybrid_swaps_only_the_named_pair(world):
    ctx = world.U[:, 1:].astype(float)
    cpl = Coupler(world.X, world.H, ctx)
    for enc in ("insample", "lpo_exact"):
        nat = materialise(build_proxy(ProxySpec(kind="pca", encoder=enc), world.X, world.U, world.H)).map(lambda k, Z: Z)
        ref = nat.map(lambda k, Z: cpl(Z, -1.0))
        a, b, h = (CITester(world.X, p, extra=ctx) for p in (nat, ref, hybrid(nat, ref, [(3, 1)])))
        assert h.partial_corr(1, 3, (5,)) == pytest.approx(b.partial_corr(1, 3, (5,)))
        assert h.partial_corr(1, 4, (5,)) == pytest.approx(a.partial_corr(1, 4, (5,)))
        assert abs(a.partial_corr(1, 3, (5,)) - b.partial_corr(1, 3, (5,))) > 1e-6


def test_withheld_sets():
    dag = np.zeros((6, 6), int)
    dag[0, 1] = dag[1, 2] = dag[3, 4] = 1
    assert withheld_sets(dag, "lpo_neighbours")[(0, 3)] == (0, 1, 3, 4)
    assert withheld_sets(dag, "lpo_component")[(0, 5)] == (0, 1, 2, 5)


@pytest.mark.parametrize("study", ["swap", "natural"])
def test_new_studies_run(tmp_path, study):
    from cei_ivae.proxy import signed_analysis as A
    cfg = dict(study=study, seeds=[0], fixed=dict(n_samples=1500, n_eval=600, n_observed=10, n_hidden=2), pairs_per_class=2,
               data=[dict(hidden_children=[4])], proxies=[dict(kind="pca"), dict(kind="fa")])
    assert run_study(cfg, tmp_path, verbose=False) == 0
    t = load_tables(tmp_path)
    assert len(getattr(A, f"{study}_tables")(t)[study])


def test_withheld_encoders_run_in_a_study(tmp_path):
    cfg = dict(study="corrections", seeds=[0], data=[dict(hidden_children=[8])],
               fixed=dict(n_samples=1500, n_eval=600, n_observed=16, n_hidden=2, expected_degree=0.4, cell="sparse"),
               proxies=[dict(kind="exact", encoder=e) for e in ("lpo_exact", "lpo_neighbours", "lpo_component")],
               baselines=["lrps_ges"], arms=["mean", "calibrated"])
    assert run_study(cfg, tmp_path, verbose=False) == 0
    assert set(load_tables(tmp_path)["graphs"].proxy) >= {"exact|lpo", "exact|lpo_neighbours", "exact|lpo_component"}
