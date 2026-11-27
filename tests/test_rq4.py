import numpy as np

from cei_ivae.proxy import ProxyDataConfig, ProxySpec, build_proxy, make_dataset
from cei_ivae.proxy.rq4 import (encoder_gap, graph_null, graph_signals, make_jobs, residuals, run_rq4_job,
                                sample_worlds, span_cca, spectrum_extra)


def test_span_cca_invariant_to_invertible_mix():
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((500, 3))
    assert span_cca(Z, Z @ rng.standard_normal((3, 3))) > 0.999
    assert span_cca(Z, rng.standard_normal((500, 3))) < 0.2


def test_graph_signals_and_gap():
    a = np.zeros((4, 4), int)
    a[0, 1] = a[1, 0] = a[1, 2] = a[2, 1] = a[0, 2] = a[2, 0] = 1      # triangle 0-1-2
    b = a.copy()
    b[0, 1] = b[1, 0] = 0                                             # remove an edge of the triangle
    g = graph_signals(a, b, {0: [0], 1: [0], 2: []})
    assert g["g_removed"] == 1 and g["g_rm_tri_frac"] == 1.0 and g["g_rm_fp_frac"] == 1.0
    gap = encoder_gap(a, b, a)
    assert gap["gap_restored_frac"] == 1.0 and gap["gap_edges"] == 1


def test_spectrum_nulls_detect_missing_confounder():
    ds = make_dataset(ProxyDataConfig(n_observed=15, n_hidden=1, hidden_children=10, n_samples=3000,
                                      hidden_strength=2.0), 0)
    R0 = residuals(ds.X, None)
    orc = build_proxy(ProxySpec(kind="oracle", k="q"), ds.X, ds.U, ds.H)
    R1 = residuals(ds.X, orc)
    assert spectrum_extra(R0)["spec_pr"] > spectrum_extra(R1)["spec_pr"]
    empty = np.zeros((15, 15), int)
    assert graph_null(R0, empty)["gn_top1_z"] > graph_null(R1, empty)["gn_top1_z"]


def test_rq4_job_runs():
    worlds = sample_worlds(1, ("linear",), seed=3, n_samples=500, n_observed=10, hidden_children=4)
    jobs = make_jobs(worlds, {"pca": {"lpo": True}}, ks=("q",))
    assert {j["proxy"]["kind"] for j in jobs} == {"none", "pca"}
    rows, adjs = run_rq4_job(jobs[1], with_eg=False)
    variants = {r["variant"] for r in rows}
    assert variants == {"ins", "lpo"}
    assert all("gap_jacc" in r and "spec_pr" in r for r in rows)
