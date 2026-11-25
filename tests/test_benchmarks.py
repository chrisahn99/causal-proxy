"""Tests of cei_ivae.benchmarks (no network: archives are built in tmp_path)."""

import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest
import yaml

from cei_ivae.benchmarks import (convention_check, cpdag_scores, dag_to_cpdag, eligible_roots, load_csuite,
                                 load_grandag, root_dependence, root_mask_sets, write_dataset)
from cei_ivae.benchmarks.loaders import BenchmarkGraph
from cei_ivae.failure_modes.datasets import collect_specs, load_dataset
from cei_ivae.synthetic.evaluate import Truth, _capped, graph_scores

# 0 -> 2 <- 1 (collider), 2 -> 3, 0 -> 4 ; node 1 and 0 are roots, 0 has 2 children
A5 = np.zeros((5, 5), dtype=int)
for i, j in [(0, 2), (1, 2), (2, 3), (0, 4)]:
    A5[i, j] = 1


def simulate(A, n=3000, seed=0):
    """Linear-Gaussian SCM with A[i, j] = 1 meaning i -> j (nodes 0..d-1 are in topological order)."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, len(A)))
    for j in range(len(A)):
        X[:, j] = X @ (A[:, j] * 0.8) + rng.standard_normal(n)
    return X


def _npy_bytes(a):
    b = io.BytesIO()
    np.save(b, a)
    return b.getvalue()


@pytest.fixture
def grandag_zip(tmp_path):
    path = tmp_path / "gd.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("folder/data1.npy", _npy_bytes(simulate(A5)))
        z.writestr("folder/DAG1.npy", _npy_bytes(A5.astype(float)))
        z.writestr("folder/CPDAG1.npy", _npy_bytes(dag_to_cpdag(A5).astype(float)))
    return path


@pytest.fixture
def csuite_zip(tmp_path):
    A = np.array([[0, 1, 1], [0, 0, 1], [0, 0, 0]])
    X = simulate(A, n=50)
    var = {"metadata_variables": [], "variables": [
        {"name": f"x{i}_0", "group_name": f"x{i}", "type": "continuous"} for i in range(3)]}
    path = tmp_path / "cs.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("variables.json", json.dumps(var))
        z.writestr("train.csv", "\n".join(",".join(f"{v:.6e}" for v in r) for r in X))
        z.writestr("adj_matrix.csv", "\n".join(",".join(map(str, r)) for r in A))
    return path, X, A


def test_load_grandag(grandag_zip):
    bg = load_grandag(grandag_zip, "B01", 1)
    assert bg.X.shape == (3000, 5) and bg.names == [f"x{i}" for i in range(5)]
    assert np.array_equal(bg.A, A5) and np.array_equal(bg.cpdag, dag_to_cpdag(A5))
    assert bg.tag == "B01__g01"


def test_load_csuite_has_no_header_row(csuite_zip):
    path, X, A = csuite_zip
    bg = load_csuite(path, "G04")
    assert bg.names == ["x0", "x1", "x2"]
    assert bg.X.shape == X.shape                      # first row is data, not a header
    assert np.allclose(bg.X[0], X[0], rtol=1e-5)
    assert np.array_equal(bg.A, A)


def test_cyclic_reference_is_rejected():
    A = np.array([[0, 1], [1, 0]])
    with pytest.raises(ValueError, match="cycle"):
        BenchmarkGraph("B01", 1, ["a", "b"], np.zeros((3, 2)), A, "exact_dag").validate()


def test_dag_to_cpdag_chain_and_collider():
    chain = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])           # a -> b -> c : all reversible
    assert np.array_equal(dag_to_cpdag(chain), skeleton_of(chain))
    coll = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 0]])            # a -> c <- b : compelled
    assert np.array_equal(dag_to_cpdag(coll), coll)


def skeleton_of(A):
    return ((A + A.T) > 0).astype(int)


def test_cpdag_scores_do_not_penalise_unidentifiable_orientations():
    chain = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
    est = skeleton_of(chain)                                     # what PC returns on a chain
    s = cpdag_scores(dag_to_cpdag(chain), est)
    assert s["cpdag_orient_acc"] == 1.0 and s["cpdag_shd"] == 0
    coll = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 0]])
    s = cpdag_scores(dag_to_cpdag(coll), skeleton_of(coll))     # compelled edges left undirected
    assert s["cpdag_orient_missed"] == 2 and s["cpdag_orient_acc"] == 0.0
    s = cpdag_scores(dag_to_cpdag(coll), coll.T)                 # reversed
    assert s["cpdag_orient_reversed"] == 2


def test_convention_check_detects_transpose():
    X = simulate(A5)
    assert convention_check(A5, X)["verdict"] == "A[i,j]: i->j"
    assert convention_check(A5.T, X)["verdict"] == "A[i,j]: j->i"


def test_root_dependence():
    rng = np.random.default_rng(0)
    r = rng.standard_normal(500)
    X = np.column_stack([r, r + 0.1 * rng.standard_normal(500), rng.standard_normal(500)])
    A = np.zeros((3, 3), dtype=int)                               # three roots, two of them near-copies
    d = root_dependence(A, X)
    assert d["n_roots"] == 3 and d["n_root_pairs_dependent"] == 1 and d["max_abs_root_corr"] > 0.9


def test_eligible_roots_and_mask_sets():
    assert eligible_roots(A5, 2) == [0]
    assert eligible_roots(A5, 1) == [0, 1]
    assert root_mask_sets(A5, 1, 5, min_children=1) == [(0,), (1,)]
    assert root_mask_sets(A5, 1, 1, seed=3, min_children=1) == root_mask_sets(A5, 1, 1, seed=3, min_children=1)
    assert len(root_mask_sets(A5, 1, 1, min_children=1)) == 1


def _bg():
    return BenchmarkGraph("B01", 1, [f"x{i}" for i in range(5)], simulate(A5), A5, "exact_dag")


def test_write_full_dataset_roundtrip(tmp_path):
    csv = write_dataset(_bg(), tmp_path)
    side = yaml.safe_load(csv.with_suffix(".yaml").read_text())
    assert side["observed"] == [f"x{i}" for i in range(5)] and side["aux_candidates"] == []
    spec = collect_specs([str(csv)])[0]
    ds = load_dataset(spec)
    assert ds.observed == side["observed"] and ds.aux_candidates == []
    truth = Truth(spec.ground_truth).align(ds.observed)
    assert truth.H.shape == (3000, 0) and np.array_equal(truth.D, A5)
    s = graph_scores(truth, A5)
    assert s["proj_f1"] == 1.0 and s["dag_orient_acc"] == 1.0 and s["n_confounded_pairs"] == 0
    npz = np.load(spec.ground_truth, allow_pickle=False)
    assert np.array_equal(npz["cpdag"], dag_to_cpdag(A5)) and str(npz["reference_type"]) == "exact_dag"


def test_write_root_masked_dataset(tmp_path):
    bg = _bg()
    csv = write_dataset(bg, tmp_path, hidden=[0])
    assert csv.name == "B01__g01__mask-x0.csv"
    spec = collect_specs([str(csv)])[0]
    ds = load_dataset(spec)
    assert ds.observed == ["x1", "x2", "x3", "x4"]               # masked column removed
    truth = Truth(spec.ground_truth).align(ds.observed)
    assert np.allclose(truth.H[:, 0], bg.X[:, 0])
    # masking a root: the directed target is the induced DAG over the observed nodes
    assert np.array_equal(truth.D, A5[1:, 1:])
    # x0's children x2 and x4 are not adjacent: they become a confounded pair
    i, j = ds.observed.index("x2"), ds.observed.index("x4")
    assert truth.confounded[i, j] == 1 and truth.confounded.sum() == 2
    assert truth.hidden_children[0].tolist() == [0, 1, 0, 1]


def test_capped_runs_without_sigalrm():
    assert _capped(lambda: 5, 1.0) == 5


def test_load_beeline_cyclic(tmp_path):
    from cei_ivae.benchmarks.loaders import load_beeline
    genes = ["G1", "G2", "G3"]
    cells = [f"c{i}" for i in range(6)]
    expr = pd.DataFrame(np.arange(18, dtype=float).reshape(3, 6), index=genes, columns=cells)
    expr.to_csv(tmp_path / "ExpressionData.csv")
    pd.DataFrame({"Gene1": ["G1", "G1", "G2", "G3", "G3"], "Gene2": ["G2", "G2", "G1", "G1", "G3"],
                  "Type": ["+", "+", "-", "+", "-"]}).to_csv(tmp_path / "GroundTruthNetwork.csv", index=False)
    pd.DataFrame({"PseudoTime1": [1, 2, 3, np.nan, np.nan, np.nan], "PseudoTime2": [np.nan] * 3 + [4, 5, 6]},
                 index=cells).to_csv(tmp_path / "PseudoTime.csv")
    bg = load_beeline(tmp_path, "B09")
    assert bg.X.shape == (6, 3) and bg.names == genes             # transposed: cells x genes
    assert np.allclose(bg.X[:, 0], expr.loc["G1"])
    assert bg.A.tolist() == [[0, 1, 0], [1, 0, 0], [1, 0, 0]]     # deduplicated, 2-cycle kept, no self-loop
    assert bg.info["n_self_loops"] == 1 and bg.info["n_two_cycles"] == 1 and bg.info["n_links"] == 4
    assert bg.extra.trajectory.tolist() == ["PseudoTime1"] * 3 + ["PseudoTime2"] * 3
    assert bg.reference_type == "cyclic"
    csv = write_dataset(bg, tmp_path / "out")
    npz = np.load(csv.parent / "truth" / f"{csv.stem}_truth.npz", allow_pickle=False)
    assert "cpdag" not in npz.files                               # no CPDAG for a cyclic reference
    assert "trajectory" in pd.read_csv(csv).columns


def test_regime_samples_and_merge():
    from cei_ivae.benchmarks.loaders import merge_identical_nodes, regime_samples
    load = np.repeat([0.1, 0.5, 0.9], 30)
    df = pd.DataFrame({"load_in": load, "load_out": load, "y": np.r_[np.zeros(20), np.ones(10)] .tolist() * 3,
                       "timestamp": np.arange(90.0)})
    agg = regime_samples(df, ["load_in"], settle_rows=10)
    assert len(agg) == 3 and agg.y.tolist() == [1.0, 1.0, 1.0]   # only the settled tail is averaged
    X = agg[["load_in", "load_out", "y"]].to_numpy()
    A = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 0]])
    names, X2, A2, merged = merge_identical_nodes(["load_in", "load_out", "y"], X, A)
    assert names == ["load_in=load_out", "y"] and X2.shape == (3, 2)
    assert A2.tolist() == [[0, 1], [0, 0]] and merged == {"load_in=load_out": ["load_in", "load_out"]}


def test_signals():
    from cei_ivae.benchmarks.signals import data_descriptors, latent_agreement, skeleton_jaccard
    chain = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
    assert skeleton_jaccard(chain, chain.T) == 1.0                       # orientation ignored
    assert skeleton_jaccard(chain, np.zeros((3, 3))) == 0.0
    assert skeleton_jaccard(np.zeros((3, 3)), np.zeros((3, 3))) == 1.0
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((500, 2))
    R = np.array([[np.cos(1), -np.sin(1)], [np.sin(1), np.cos(1)]])
    a = latent_agreement(Z, Z @ R)                                       # same span, rotated
    assert a["seed_span_r2"] > 0.99 and a["seed_mcc"] < 0.9
    assert latent_agreement(Z, rng.standard_normal((500, 2)))["seed_span_r2"] < 0.05
    x = rng.standard_normal(800)
    lin = np.column_stack([x, x + 0.01 * rng.standard_normal(800), rng.standard_normal(800)])
    d = data_descriptors(lin, nonlinear=False)
    assert d["r2_self_max"] > 0.99 and d["cond_corr"] > 1000              # near-deterministic pair
    curved = np.column_stack([x, np.sin(2 * x) + 0.1 * rng.standard_normal(800)])
    assert data_descriptors(curved)["nonlin_gap"] > 0.3                  # non-linear dependence


def test_u_signals():
    from cei_ivae.benchmarks.signals import latent_ci_given_u, modulation_snr, redundancy
    rng = np.random.default_rng(0)
    u = rng.integers(0, 8, 4000)
    sd = rng.uniform(0.3, 3.0, (8, 2))
    mu = rng.uniform(-2, 2, (8, 2))
    var_mod = rng.standard_normal((4000, 2)) * sd[u]                     # variance-only modulation
    mean_mod = rng.standard_normal((4000, 2)) + mu[u]                    # mean-only modulation
    none = rng.standard_normal((4000, 2))
    s_var, s_mean, s_none = modulation_snr(var_mod, u), modulation_snr(mean_mod, u), modulation_snr(none, u)
    assert s_var["lambda_min_snr_var"] > 5 and s_var["lambda_min_snr_mean"] < 3
    assert s_mean["lambda_min_snr_mean"] > 5 and s_mean["lambda_min_snr_var"] < 3
    assert s_none["lambda_min_snr_full"] < 2 and s_none["lambda_n_levels"] == 8
    # independent given u -> ~0 rejections; a latent that mixes the other -> rejected
    assert latent_ci_given_u(var_mod, u) == 0.0
    mixed = np.column_stack([var_mod[:, 0], var_mod[:, 0] + 0.5 * var_mod[:, 1]])
    assert latent_ci_given_u(mixed, u) == 1.0
    assert np.isnan(latent_ci_given_u(var_mod[:, :1], u))
    X = np.column_stack([var_mod[:, 0] + 0.01 * rng.standard_normal(4000), rng.standard_normal(4000)])
    assert redundancy(var_mod[:, :1], X)["redundancy_max"] > 0.99
