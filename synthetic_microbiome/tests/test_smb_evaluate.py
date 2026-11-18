"""Tests of the microbiome-inspired study's evaluation code (synthetic_microbiome/smb).

    pytest synthetic_microbiome/tests
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# ----------------------------------------------------------------------------
# Evaluation against ground truth (failure-mode study)
# ----------------------------------------------------------------------------
def test_truth_and_graph_scores(tmp_path):
    from cei_ivae.data import make_toy_microbiome
    from smb.evaluate import Truth, graph_scores, latent_scores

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


