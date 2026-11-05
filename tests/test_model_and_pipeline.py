"""Tests for the IVAE model, training, causal discovery and the end-to-end pipeline (fast settings)."""

import numpy as np
import pytest
import torch

from cei_ivae.causal import CausalConfig, causallearn_to_adj, discover, latent_footprints, latent_loadings
from cei_ivae.data import DataConfig, make_toy_microbiome, prepare_data
from cei_ivae.metrics import graph_metrics, mean_corr_coef
from cei_ivae.models import IVAE, IVAEConfig
from cei_ivae.pipeline import PipelineConfig, run_pipeline
from cei_ivae.training import TrainConfig, encode_latents, load_model, save_model, train_ivae

FAST = TrainConfig(epochs=3, batch_size=64, log_every=0)


@pytest.fixture(scope="module")
def toy():
    return make_toy_microbiome(n_samples=600, n_microbes=6, n_hidden=2, hidden_children=3, seed=0)


@pytest.mark.parametrize("aux_dim,prior_mean,dec_var", [(4, "zero", "learn"), (4, "learn", 0.1), (0, "zero", "learn")])
def test_ivae_forward_shapes(aux_dim, prior_mean, dec_var):
    m = IVAE(7, aux_dim, IVAEConfig(latent_dim=3, prior_mean=prior_mean, decoder_var=dec_var, hidden_dim=16))
    x, u = torch.randn(5, 7), torch.randn(5, aux_dim)
    loss, stats = m.loss(x, u)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert m.encode(x, u).shape == (5, 3)
    assert m.decoder_jacobian(torch.randn(4, 3)).shape == (4, 7, 3)


def test_train_save_load(toy, tmp_path):
    d = prepare_data(DataConfig(feature_prefix="taxon_", aux=["age_group", "diet"], aux_combine=True), df=toy.df)
    r = train_ivae(d.X, d.U, IVAEConfig(latent_dim=2, hidden_dim=16), FAST, Z_true=toy.hidden)
    assert len(r.history["train_loss"]) == 3 and "mcc" in r.history
    Z = encode_latents(r.model, d.X, d.U)
    save_model(r.model, tmp_path / "m.pt")
    Z2 = encode_latents(load_model(tmp_path / "m.pt"), d.X, d.U)
    np.testing.assert_allclose(Z, Z2, atol=1e-5)


def test_mcc_perfect_and_permuted():
    z = np.random.default_rng(0).normal(size=(500, 3))
    assert mean_corr_coef(z, z[:, [2, 0, 1]] * [-2, 1, 3]) == pytest.approx(1.0)


def test_causallearn_conversion():
    G = np.array([[0, -1, -1], [1, 0, 0], [-1, 0, 0]])  # 0->1, 0--2
    A = causallearn_to_adj(G)
    assert A[0, 1] == 1 and A[1, 0] == 0
    assert A[0, 2] == 1 and A[2, 0] == 1


def test_oracle_augmented_removes_spurious_edges():
    """With the TRUE hidden factor appended, PC should not report confounded pairs."""
    toy = make_toy_microbiome(n_samples=3000, n_microbes=6, n_hidden=1, hidden_children=4,
                              expected_degree=0.0, seed=0)          # no true edges at all
    d = prepare_data(DataConfig(feature_prefix="taxon_"), df=toy.df)
    cfg = CausalConfig(alpha=0.001)
    naive = graph_metrics(toy.adj_microbes, discover(d.X, d.feature_names, mode="observed", config=cfg).feature_graph.adj)
    oracle = graph_metrics(toy.adj_microbes,
                           discover(d.X, d.feature_names, toy.hidden, mode="augmented", config=cfg).feature_graph.adj)
    assert len(naive["extra_edges"]) > 0
    assert len(oracle["extra_edges"]) == 0


def test_latent_mode_and_decoding(toy):
    d = prepare_data(DataConfig(feature_prefix="taxon_", aux=["diet"]), df=toy.df)
    r = train_ivae(d.X, d.U, IVAEConfig(latent_dim=2, hidden_dim=16), FAST)
    Z = encode_latents(r.model, d.X, d.U)
    L = latent_loadings(r.model, Z, d.feature_names, ["z1", "z2"])
    assert L.shape == (len(d.feature_names), 2) and np.allclose(L.max(axis=0), 1)
    res = discover(d.X, d.feature_names, Z, ["z1", "z2"], mode="latent", footprints=latent_footprints(L))
    assert res.feature_graph.adj.shape == (len(d.feature_names),) * 2


def test_pipeline_end_to_end(toy, tmp_path):
    toy.save(tmp_path, "toy")
    cfg = PipelineConfig.from_dict({
        "data": {"path": str(tmp_path / "toy.csv"), "feature_prefix": "taxon_",
                 "aux": ["age_group", "diet"], "aux_combine": True,
                 "ground_truth": str(tmp_path / "toy_ground_truth.npz")},
        "model": {"latent_dim": 2, "hidden_dim": 16},
        "training": {"epochs": 2, "log_every": 0},
        "causal": {"modes": ["observed", "augmented", "latent"]},
        "output": {"dir": str(tmp_path / "out"), "run_name": "t"},
    })
    res = run_pipeline(cfg, make_figures=True)
    for f in ["latents.csv", "metrics.json", "model.pt", "graph_augmented.csv", "figures/graph_observed.png"]:
        assert (tmp_path / "out" / "t" / f).exists(), f
    assert "mcc" in res.metrics and "graph_oracle" in res.metrics


def test_bad_config_key_raises():
    with pytest.raises(ValueError):
        PipelineConfig.from_dict({"model": {"latent_dimension": 3}})
