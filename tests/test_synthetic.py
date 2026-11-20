"""Tests of the generic synthetic SCM generator and its evaluation (cei_ivae.synthetic)."""
import numpy as np

from cei_ivae.synthetic import SCMConfig, describe, generate, graphs
from cei_ivae.synthetic.evaluate import Truth, graph_scores, latent_scores, skeleton_pc_always


def test_latent_projection_hand_example():
    # 0 -> 1 -> 2 (1 hidden: mediator) ; 3 -> 0, 3 -> 4 (3 hidden: confounder)
    A = np.zeros((5, 5), int)
    for a, b in [(0, 1), (1, 2), (3, 0), (3, 4)]:
        A[a, b] = 1
    obs, D, B = graphs.latent_projection(A, np.array([1, 3]))
    assert list(obs) == [0, 2, 4]
    assert D[0, 1] == 1 and D.sum() == 1                    # 0 -> 2 through the hidden mediator
    assert B[0, 2] == B[2, 0] == 1 and B.sum() == 2         # 0 <-> 4 through the hidden confounder


def test_mag_skeleton_matches_dag2pag():
    for seed in range(15):
        rng = np.random.default_rng(seed)
        d = int(rng.integers(5, 9))
        A = graphs.random_dag(d, 2.5, "er", rng)
        hid = np.sort(rng.choice(d, 2, replace=False))
        assert np.array_equal(graphs.mag_skeleton(A, hid), graphs.mag_skeleton_causallearn(A, hid))


def test_generate_reproducible_and_all_options():
    a = generate(SCMConfig(n_samples=300), seed=3)
    b = generate(SCMConfig(n_samples=300), seed=3)
    assert a.df.equals(b.df) and np.array_equal(a.A, b.A)
    for kw in [dict(masking=m) for m in ("random", "source", "mediator", "hub")] + \
              [dict(mechanism=m) for m in ("additive", "mlp", "nonadditive", "pnl")] + \
              [dict(noise="student3", heteroscedastic=True), dict(graph="sf"), dict(env_target="observed")]:
        ds = generate(SCMConfig(n_samples=300, **kw), seed=1)
        X = ds.df[ds.observed_names].to_numpy()
        assert np.isfinite(X).all() and np.allclose(X.std(0), 1, atol=1e-6)
        assert ds.H.shape == (300, 3) and describe(ds)["n_proj_edges"] >= describe(ds)["n_dag_edges"] - 0


def test_scores_on_truth(tmp_path):
    ds = generate(SCMConfig(n_samples=2000), seed=0)
    ds.save(tmp_path, "t")
    t = Truth(tmp_path / "truth" / "t_truth.npz")
    s = graph_scores(t, t.D)
    assert s["proj_f1"] == 1.0 and s["proj_orient_acc"] == 1.0 and s["frac_confounded_pairs_linked"] == 0
    ls = latent_scores(t, t.H)
    assert ls["mcc"] > 0.999 and ls["span_r2"] > 0.999
    # always conditioning on the true H recovers the skeleton (linear-Gaussian, n = 2000)
    est = skeleton_pc_always(ds.df[ds.observed_names].to_numpy(), ds.H, 0.01)
    assert graph_scores(t, est, oriented=False)["proj_f1"] > 0.9
