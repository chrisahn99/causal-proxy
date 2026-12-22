"""Tests of the common-ground layer (docs/COMMON_GROUND.md): nested N, graph families, transforms, scoring rules,
u as context, baselines, transfer loader, skip rules and the aggregation."""
from dataclasses import replace

import numpy as np
import pytest

from cei_ivae.proxy import CITester, ProxyDataConfig, ProxySpec, build_proxy, make_dataset, nodes_learner, pc_always
from cei_ivae.proxy import scoring as S
from cei_ivae.proxy.generator import dataset_id, world_id
from cei_ivae.proxy.learners import ContextCIT, LearnerResult


@pytest.fixture(scope="module")
def world():
    return make_dataset(ProxyDataConfig(n_samples=2000, n_observed=10, hidden_children=4), seed=0)


# ----------------------------------------------------------------------------
# generator
# ----------------------------------------------------------------------------
def test_nested_n_is_the_same_world():
    c = ProxyDataConfig(n_samples=3000, n_observed=12, hidden_children=4)
    full = make_dataset(c, 0)
    small = make_dataset(replace(c, n_eval=800), 0)
    assert small.X.shape == (800, 12) and np.allclose(small.X.std(0), 1)
    assert np.allclose(np.corrcoef(small.X[:, 0], full.X[:800, 0])[0, 1], 1)        # same rows, re-standardised
    assert (small.truth.D == full.truth.D).all() and (small.u == full.u[:800]).all()
    assert world_id(small.config, 0) == dataset_id(c, 0) != dataset_id(small.config, 0)
    # ids of configs without n_eval are unchanged by the new field
    assert dataset_id(c, 0) == "d12_q3_c4_n3000_linear_variance_uA_s" + "0_" + dataset_id(c, 0).split("_")[-1]
    assert "n_eval" not in c.id_dict()
    # without nesting, the same seed at another N redraws the parameters (why nesting is needed)
    other = make_dataset(replace(c, n_samples=3001), 0)
    assert (other.truth.D == full.truth.D).all()
    assert other.raw.params["env_log_var"] != full.raw.params["env_log_var"]
    assert not ProxyDataConfig(n_samples=100, n_eval=200).is_valid()


@pytest.mark.parametrize("graph", ["tiered", "hub", "modular"])
def test_rq3_graph_families(graph):
    ds = make_dataset(ProxyDataConfig(n_samples=200, n_observed=30, graph=graph, expected_degree=2.0), seed=3)
    assert ds.truth.dag.sum() == 30                                   # m = degree * d / 2 edges, as in RQ3
    from cei_ivae.synthetic.graphs import topological_order
    topological_order(ds.truth.dag)                                   # acyclic


# ----------------------------------------------------------------------------
# transforms
# ----------------------------------------------------------------------------
def test_shear_and_rotation(world):
    base = build_proxy(ProxySpec(kind="noisy_oracle", r2=0.9), world.X, world.U, world.H, seed=2)
    rot = build_proxy(ProxySpec(kind="noisy_oracle", r2=0.9, transform="rotate"), world.X, world.U, world.H, seed=2)
    sh = build_proxy(ProxySpec(kind="noisy_oracle", r2=0.9, transform="shear"), world.X, world.U, world.H, seed=2)
    Z, Zs = base.get(()), sh.get(())
    Zstd = (Z - Z.mean(0)) / Z.std(0)
    assert np.allclose(Zs[:, 1] - 0.5 * (Zs[:, 0] ** 2 - 1), Zstd[:, 1])            # z1 += s (z0^2 - 1), invertible
    # RQ3's blocking control: Fisher-z is exactly invariant to an invertible linear re-mix of the block
    for i, j, Sset in ((0, 3, []), (1, 5, [2])):
        assert abs(CITester(world.X, base).test_pair(i, j, Sset) - CITester(world.X, rot).test_pair(i, j, Sset)) < 1e-8
    assert ProxySpec(kind="pca", transform="shear", strength=0.1).label().endswith("shear=0.1")
    assert "strength" not in ProxySpec().id_dict()                     # job ids of older configs unchanged


# ----------------------------------------------------------------------------
# scoring
# ----------------------------------------------------------------------------
def test_pag_rules():
    M = np.zeros((4, 4), int)
    M[0, 1], M[1, 0] = S.ARROW, S.ARROW          # 0 <-> 1: no edge
    M[1, 2], M[2, 1] = S.CIRCLE, S.CIRCLE        # 1 o-o 2: edge (strict: no edge)
    M[2, 3], M[3, 2] = S.TAIL, S.ARROW           # 2 -> 3 (mark at 2 is a tail, at 3 an arrow)
    sk = S.pag_skeleton(M)
    assert sk[0, 1] == 0 and sk[1, 2] == 1 and sk[2, 3] == 1
    assert S.pag_skeleton(M, strict=True)[1, 2] == 0
    H = S.arrowheads(LearnerResult(adj=sk, output="pag", marks=M))
    assert H[2, 3] == 1 and H[3, 2] == 0


def test_dag_to_cpdag():
    D = np.zeros((4, 4), int)
    D[0, 2] = D[1, 2] = D[2, 3] = 1              # v-structure 0 -> 2 <- 1, then 2 -> 3 by Meek R1
    C = S.dag_to_cpdag(D)
    assert (C == D).all()
    chain = np.zeros((3, 3), int)
    chain[0, 1] = chain[1, 2] = 1
    assert (S.dag_to_cpdag(chain) == S.skeleton(chain)).all()       # a chain stays undirected


def test_pair_classes_and_perfect_scores(world):
    cl = S.pair_classes(world.truth)
    total = cl["T"].astype(int) + cl["C"] + cl["O"]
    assert (total == 1).all()
    cp = S.dag_to_cpdag(world.truth.D)
    sc = S.score(world.truth, LearnerResult(adj=cp))
    assert sc["skel_f1"] == 1 and sc["C_linked"] == 0 and sc["O_linked"] == 0 and sc["cpdag_shd"] == 0
    assert sc["ahp"] in (1.0,) or np.isnan(sc["ahp"])
    assert sc["n_pairs_Ou"] <= sc["n_pairs_O"]


def test_jaccard_and_flips(world):
    A = S.dag_to_cpdag(world.truth.D)
    assert S.jaccard_distance(np.zeros((3, 3)), np.zeros((3, 3))) == 0.0
    B = A.copy()
    i, j = np.argwhere(np.triu(world.truth.confounded, 1))[0]
    B[i, j] = B[j, i] = 1
    f = S.flips_by_class(world.truth, A, B)
    assert f["n_flips"] == 1 and f["flips_C"] == 1 and f["flips_T"] == 0


def test_sortability_bounds(world):
    s = S.r2_sortability(world.X, world.truth.D)
    assert 0 <= s <= 1


# ----------------------------------------------------------------------------
# u as context and the causal-learn CI-test plug-in
# ----------------------------------------------------------------------------
@pytest.mark.skipif(ContextCIT is None, reason="causal-learn without register_ci_test")
def test_context_cit_matches_citester(world):
    U = world.U[:, 1:]
    prov = build_proxy(ProxySpec(kind="oracle"), world.X, world.U, world.H)
    data = np.column_stack([prov.get(()), world.X])
    cit = ContextCIT(data, ctx=U, ci_method="fisherz")
    t = CITester(world.X, prov, extra=U)
    for i, j, Sset in ((0, 3, []), (2, 7, [1, 4])):
        # in [Z, X] the pair is (3 + i, 3 + j) and the latents 0..2 are conditioned on explicitly
        p1 = cit(3 + i, 3 + j, [0, 1, 2] + [3 + s for s in Sset])
        assert abs(p1 - t.test_pair(i, j, Sset)) < 1e-6
    assert 0 <= ContextCIT(data, ctx=U, ci_method="gcm")(3, 5, [0]) <= 1


def test_gcm_context_is_linear(world):
    from cei_ivae.proxy.citests import residualize
    y = world.X[:, 0]
    r_ctx = residualize(y, world.X[:, [1, 2]], "rff", ctx=world.U[:, 1:])
    r_mix = residualize(y, np.column_stack([world.X[:, [1, 2]], world.U[:, 1:]]), "rff")
    assert r_ctx.shape == r_mix.shape and not np.allclose(r_ctx, r_mix)


def test_node_learners_with_context_and_fci_marks(world):
    U = world.U[:, 1:]
    res = nodes_learner("fci_nodes", world.X, np.zeros((len(world.X), 0)), context=U, max_k=2)
    assert res.output == "pag" and res.marks.shape == (10, 10)
    assert (S.xx_skeleton(res) <= S.skeleton(res.adj)).all()         # <-> removed, nothing added
    res = nodes_learner("pc_nodes", world.X, world.H, context=U, ci_test="gcm", max_k=1)
    assert res.adj.shape == (10, 10) and res.info["latents_as_nodes"]


def test_baselines(world):
    from cei_ivae.proxy.baselines import run_baseline
    U = world.U[:, 1:]
    for name in ("fci", "jci_fci", "ges", "lrps_ges", "lrps_pc", "r2sort"):
        r = run_baseline(name, world.X, ctx=U, u=world.u, max_k=2)
        sc = S.score(world.truth, r)
        assert 0 <= sc["skel_f1"] <= 1, name
        if name in ("fci", "jci_fci"):
            assert r.output == "pag" and "cset_f1" in sc
    with pytest.raises(NotImplementedError):
        run_baseline("decamfounder", world.X)


def test_loo_confounded_set_oracle(world):
    U = world.U[:, 1:]
    t = CITester(world.X, build_proxy(ProxySpec(kind="oracle"), world.X, world.U, world.H), extra=U)
    r = pc_always(t, footprints=False)
    sc = S.score(world.truth, r, tester=t, loo_cset=True)
    assert sc["cset_f1"] > 0.8


# ----------------------------------------------------------------------------
# sweep: skip rules, blocks, benchmarks, common columns, aggregation
# ----------------------------------------------------------------------------
def test_skip_rules():
    from cei_ivae.proxy.sweep import _skip
    rules = [{"ci_test": "gcm", "n_gt": 5000, "unless": [{"kind": ["none", "oracle"]}, {"encoder": "lpo_exact"}]}]
    ctx = dict(ci_test="gcm", kind="pca", encoder="insample", n=20000)
    assert _skip(rules, ctx)
    assert not _skip(rules, {**ctx, "n": 5000})
    assert not _skip(rules, {**ctx, "kind": "none"})
    assert not _skip(rules, {**ctx, "encoder": "lpo_exact"})
    assert not _skip(rules, {**ctx, "ci_test": "fisherz"})


def test_data_blocks():
    from cei_ivae.proxy.sweep import expand_jobs, load_config
    cfg = load_config(dict(name="t", data=dict(fixed=dict(n_samples=300, n_observed=8, hidden_children=3), seeds=1,
                                               blocks=[{"grid": {"graph": ["er", "hub"]}},
                                                       {"grid": {"expected_degree": [1.0, 2.0]}}]),
                           proxies=[{"kind": "none"}]))
    ids = [j["dataset_id"] for j in expand_jobs(cfg)]
    assert len(ids) == 3 == len(set(ids))              # er/degree-2 appears in both blocks: deduplicated


def test_transfer_loader(tmp_path):
    from cei_ivae.benchmarks.build import write_dataset
    from cei_ivae.benchmarks.loaders import BenchmarkGraph
    from cei_ivae.proxy.transfer import load_masked
    rng = np.random.default_rng(0)
    A = np.zeros((5, 5), int)
    A[0, 1] = A[0, 2] = A[1, 3] = A[2, 4] = 1           # root 0 has children 1 and 2
    X = rng.standard_normal((300, 5))
    for j in range(1, 5):
        X[:, j] += X[:, np.flatnonzero(A[:, j])].sum(1)
    bg = BenchmarkGraph(bench_id="T01", graph_id=3, names=[f"V{i}" for i in range(5)], X=X, A=A, reference_type="dag")
    csv = write_dataset(bg, tmp_path, hidden=[0])
    ds = load_masked(csv.with_suffix(".yaml"))
    assert ds.X.shape == (300, 4) and ds.H.shape == (300, 1) and ds.U.shape == (300, 1)
    assert ds.descriptors["source_graph"] == "T01/g3"
    assert S.pair_classes(ds.truth)["C"].sum() == 1     # the two children of the masked root


def test_common_sweep_and_analysis(tmp_path):
    from cei_ivae.proxy import analysis as A, common_analysis as CA, run_sweep
    cfg = dict(name="cg_test", common_ground=True,
               data=dict(grid=dict(n_eval=[400, 800]),
                         fixed=dict(n_samples=800, n_observed=8, hidden_children=3), seeds=2),
               proxies=[{"kind": "none"}, {"kind": "oracle"}, {"kind": "noisy_oracle", "r2": [0.8, 0.95]},
                        {"kind": "pca", "k": "q", "encoder": "lpo_exact"},
                        {"kind": "noisy_oracle", "r2": 0.9, "transform": ["none", "shear"]}],
               model_seeds=2,
               discovery=dict(learner=["pc_always", "fci", "ges"], ci_test=["fisherz"], condition_on_u=[True],
                              correction=["none", "posterior"], max_k=2),
               diagnostics=["leakage"])
    run_sweep(cfg, tmp_path, workers=1, verbose=False)
    df = A.load_runs(tmp_path)
    for c in ("skel_f1", "C_linked_share", "O_linked_share", "Ou_linked_share", "world_id", "n_used",
              "span_r2_pair", "desc_r2_sortability", "output"):
        assert c in df.columns, c
    assert set(df.n_used) == {400, 800}
    assert (df[df.learner == "fci"].output == "pag").all()
    assert df[df.learner == "fci"].kind.eq("none").all()            # no-proxy baselines run once per dataset
    w = CA.add_delta_ref(CA.add_naive_pairing(CA.world_average(df)))
    assert w[(w.kind == "none") & (w.learner == "pc_always")].d_skel_f1.abs().max() == 0
    assert w[w.kind == "pca"].delta_ref_skel_f1.notna().all()
    summ = CA.paired_summary(w, by=["n_used"])
    assert {"ci_lo", "ci_hi", "won", "lost"} <= set(summ.columns)
    assert not CA.table1(w, n=800).empty
    st = CA.stability(tmp_path, df)
    assert set(st.comparison) >= {"native_vs_shear", "seed_vs_seed"}
    assert {"flips_T", "flips_C", "flips_O"} <= set(st.columns)


def test_loo_modes_avoid_collider(world):
    U = world.U[:, 1:]
    t = CITester(world.X, build_proxy(ProxySpec(kind="oracle"), world.X, world.U, world.H), extra=U)
    cp = S.dag_to_cpdag(world.truth.D)
    f = {m: S.confounded_set_scores(world.truth, S.loo_confounded_set(t, cp, mode=m))["cset_f1"]
         for m in ("mb", "pa_und", "pa")}
    assert f["pa_und"] >= f["mb"] - 1e-9 and all(0 <= v <= 1 for v in f.values())


def test_job_checkpoints_resume(tmp_path, monkeypatch):
    from cei_ivae.proxy import sweep as SW
    cfg = SW.load_config(dict(name="ck", common_ground=True,
                              data=dict(fixed=dict(n_samples=400, n_observed=8, hidden_children=3), seeds=1),
                              proxies=[{"kind": "none"}],
                              discovery=dict(learner=["pc_always", "fci"], condition_on_u=[True], max_k=2,
                                             skip=[{"learner": "ges", "hidden_children": 3}])))
    job = SW.expand_jobs(cfg)[0]
    ck, log = tmp_path / "ck", tmp_path / "progress.log"
    ck.mkdir()
    rows1, adj1 = SW.run_job(job, cfg, ckpt=ck, log=log)
    assert len(list(ck.glob("*.pkl"))) == 2 and "start" in log.read_text()

    def boom(*a, **k):
        raise RuntimeError("learner should not run again")
    monkeypatch.setattr(SW, "pc_always", boom)
    monkeypatch.setattr(SW, "run_baseline", boom)
    rows2, adj2 = SW.run_job(job, cfg, ckpt=ck, log=log)        # resumed entirely from checkpoints
    assert [r["skel_f1"] for r in rows1] == [r["skel_f1"] for r in rows2]
    assert set(adj1) == set(adj2) and all((adj1[k] == adj2[k]).all() for k in adj1)
    assert "reused checkpoint" in log.read_text()


def test_worker_cleans_checkpoints(tmp_path):
    from cei_ivae.proxy import sweep as SW
    cfg = SW.load_config(dict(name="ck2", data=dict(fixed=dict(n_samples=300, n_observed=6, hidden_children=3),
                                                    seeds=1), proxies=[{"kind": "oracle"}]))
    SW.run_sweep(cfg, tmp_path, workers=1, verbose=False)
    assert len(list((tmp_path / "parts").glob("*.csv"))) == 1
    assert not any((tmp_path / "ckpt").iterdir()) and (tmp_path / "progress.log").exists()


@pytest.mark.parametrize("width", ["median", "empirical"])
def test_fast_kci_matches_causal_learn(width):
    from causallearn.utils.KCI.KCI import KCI_CInd
    from cei_ivae.proxy.citests import kci_pvalue
    ds = make_dataset(ProxyDataConfig(n_samples=300, n_observed=8, hidden_children=3, mechanism="mlp"), 1)
    U = ds.U[:, 1:]
    for i, j, cond, H in ((0, 1, [2], True), (0, 3, [], False), (2, 5, [1, 4], True), (1, 6, [3], False)):
        W = np.column_stack([ds.X[:, cond], ds.H if H else np.zeros((300, 0))])
        ref = KCI_CInd(approx=True, est_width=width).compute_pvalue(ds.X[:, [i]], ds.X[:, [j]],
                                                                    np.column_stack([W, U]))[0]
        assert abs(kci_pvalue(ds.X[:, i], ds.X[:, j], W, width, ctx=U) - ref) < 2e-3


def test_core_config_is_frozen():
    """core.yaml is pre-registered. To change the protocol, write a new config; do not edit this one."""
    from pathlib import Path
    from cei_ivae.proxy.sweep import config_digest
    d = Path(__file__).parents[1] / "configs" / "common_ground"
    assert config_digest(d / "core.yaml") == (d / "core.lock").read_text().split()[0]


def test_warns_when_protocols_mix(tmp_path):
    from cei_ivae.proxy import run_sweep
    cfg = dict(name="mix", data=dict(fixed=dict(n_samples=300, n_observed=6, hidden_children=3), seeds=1),
               proxies=[{"kind": "none"}], discovery=dict(alpha=[0.01]))
    run_sweep(cfg, tmp_path, verbose=False)
    with pytest.warns(UserWarning, match="alpha"):
        run_sweep(dict(cfg, discovery=dict(alpha=[0.05])), tmp_path, verbose=False)
