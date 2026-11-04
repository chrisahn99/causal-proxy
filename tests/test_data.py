"""Tests for data generation, preprocessing and auxiliary encoding."""

import numpy as np
import pandas as pd
import pytest

from cei_ivae.data import (AuxSpec, DataConfig, apply_steps, encode_auxiliary, load_ground_truth,
                           make_toy_microbiome, prepare_data)


def test_toy_shapes_and_dag():
    toy = make_toy_microbiome(n_samples=300, n_microbes=6, n_hidden=2, hidden_children=3, seed=0)
    assert toy.df.shape[0] == 300
    assert len(toy.feature_cols) == 6
    assert toy.hidden.shape == (300, 2)
    assert np.all(np.tril(toy.adj_microbes) == 0)          # upper triangular -> acyclic
    assert (toy.adj_hidden.sum(1) == 3).all()
    for a, b in toy.spurious_pairs():
        assert a in toy.feature_cols and b in toy.feature_cols


def test_toy_is_reproducible():
    a = make_toy_microbiome(n_samples=100, seed=3).df
    b = make_toy_microbiome(n_samples=100, seed=3).df
    pd.testing.assert_frame_equal(a, b)


def test_save_and_load_ground_truth(tmp_path):
    toy = make_toy_microbiome(n_samples=100, seed=0)
    csv = toy.save(tmp_path, "t")
    gt = load_ground_truth(tmp_path / "t_ground_truth.npz")
    assert csv.exists()
    assert gt.feature_cols == toy.feature_cols
    np.testing.assert_array_equal(gt.adj_microbes, toy.adj_microbes)


def test_clr_rows_sum_to_zero():
    X = pd.DataFrame(np.random.default_rng(0).integers(0, 50, (20, 5)), columns=list("abcde"))
    Y = apply_steps(X, [{"name": "clr", "pseudocount": 1.0}])
    np.testing.assert_allclose(Y.sum(axis=1), 0, atol=1e-9)


def test_unknown_step_raises():
    with pytest.raises(ValueError):
        apply_steps(pd.DataFrame({"a": [1.0]}), [{"name": "nope"}])


def test_aux_encoding_modes():
    df = pd.DataFrame({"g": ["a", "b", "a", "c"], "d": ["x", "x", "y", "y"], "age": [10, 20, 30, 40]})
    U, names = encode_auxiliary(df, ["g", "d"])
    assert U.shape == (4, 5) and len(names) == 5
    U, names = encode_auxiliary(df, ["g", "d"], combine=True)
    assert U.shape[1] == 4 and np.allclose(U.sum(1), 1)          # one segment per row
    U, _ = encode_auxiliary(df, [AuxSpec("age", "continuous")])
    assert U.shape == (4, 1) and abs(U.mean()) < 1e-6
    U, _ = encode_auxiliary(df, [{"column": "age", "type": "continuous", "bins": 2}])
    assert U.shape == (4, 2)
    U, _ = encode_auxiliary(df, [])
    assert U.shape == (4, 0)


def test_prepare_data_prefix():
    toy = make_toy_microbiome(n_samples=200, seed=0)
    d = prepare_data(DataConfig(feature_prefix="taxon_", aux=["diet"]), df=toy.df)
    assert d.X.shape == (200, len(toy.feature_cols))
    assert d.U.shape == (200, 2)
    np.testing.assert_allclose(d.X.mean(0), 0, atol=1e-5)
