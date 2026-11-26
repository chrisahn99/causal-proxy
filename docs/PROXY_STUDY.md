# Learned-confounder-proxy study: user guide

**Research question.** When does conditioning on learned confounder proxies help structure learning?

The research direction, the background, the expected contribution and the four research questions (RQ1 to RQ4) are explained in
[`docs/research_direction/research_direction.pdf`](research_direction/research_direction.pdf). Read it first.

This file is the reference for the code: `src/cei_ivae/proxy/`, `scripts/proxy_sweep.py`,
`scripts/proxy_summary.py` and `configs/proxy/`.

---

## 1. Five-minute start

```bash
# environment (once): see docs/INSTALL.md; then, from the repository root
pip install -e ".[dev]"
pytest -q tests/test_proxy.py                       # ~5 s

# smoke sweep: 2 tiny worlds, every component once (~10 s with 4 workers)
python scripts/proxy_sweep.py --config configs/proxy/smoke.yaml --workers 4
python scripts/proxy_summary.py --out results/proxy/smoke
```

Results land in `results/proxy/<name>/`, which git ignores.

---

## 2. What one run does

```text
 world (synthetic SCM)          proxy ẑ                         learner over X                    scores
 X (n×d), u, and the truth ──►  none / oracle / noisy oracle ──► pc_always: every CI test of  ──►  X-X graph vs truth
 (H, DAG, confounded pairs)     xproj / pca / vae / ivae         X_i ⫫ X_j | X_S also           (missed, spurious,
                                × encoder: insample, crossfit,   conditions on ẑ_(i,j)          confounded pairs)
                                  lpo_blocks, lpo_exact          pc_nodes / fci_nodes /         footprints ẑ → X
                                × transform: none/rotate/...     ges_nodes: ẑ as nodes          R²(H|ẑ), MCC, leakage
                                                                 tests: fisherz / gcm / kci     + diagnostics (no truth)
```

* A **world** is drawn by `cei_ivae.proxy.generator.make_dataset(ProxyDataConfig, seed)`.
  * It has `q` hidden confounders, which are root nodes, independent given `u`.
  * It has a sparse DAG over the `d` observed variables.
  * Each confounder has `hidden_children` observed children.
  * `u` has a chosen **causal role** (`u_role`) and a chosen **modulation** (`modulation`).
* A **proxy** is built by `cei_ivae.proxy.encoders.build_proxy(ProxySpec, X, U, H)`.
  * It answers one question: "which latent block does the test of the pair (X_i, X_j) condition on?"
  * For a leave-pair-out encoder, that block is computed without X_i and X_j.
* A **learner** returns a graph over X only.
  * `pc_always` is the study's default. Every test conditions on the block, which is the only way to use pair-specific blocks.
  * `pc_nodes` is the team's current pipeline: causal-learn PC on [ẑ, X] with tiers.
* **Scores** compare the graph with the truth. **Diagnostics** never look at the truth.

---

## 3. Sweep configs

A sweep is one YAML file. One **job** is one (world, proxy, model seed). The job builds the proxy once, which is the expensive part. It then runs every compatible learner × CI test × alpha × u-conditioning on that proxy.

```yaml
name: my_sweep                    # default output dir: results/proxy/my_sweep
data:
  grid:                           # cartesian product of these lists
    n_observed: [10, 30]
    hidden_children: [2, 5]
  fixed: {n_hidden: 3, mechanism: linear, modulation: variance, u_role: A}
  seeds: 5                        # data seeds 0..4 (or an explicit list)
proxies:                          # list-valued fields are expanded
  - {kind: none}
  - {kind: noisy_oracle, r2: [0.9, 0.99]}
  - {kind: ivae, k: [q, q+1], encoder: [insample, lpo_blocks], blocks: 5}
model_seeds: 3                    # encoder seeds (deterministic proxies run once)
discovery:
  learner: [pc_always, pc_nodes]
  ci_test: [fisherz]
  alpha: [0.01]
  condition_on_u: [false]
  max_k: 3
diagnostics: [spectrum, copy, factorization, ux, elbo, leakage]
```

### 3.1 `data`: the worlds (`ProxyDataConfig`)

| field | default | meaning |
|---|---|---|
| `n_samples` | 5000 | N |
| `n_observed` | 10 | d, the number of observed variables |
| `n_hidden` | 3 | q, the number of hidden confounders |
| `hidden_children` | 5 | children per confounder (**pervasiveness**). Worlds with more children than `n_observed` are dropped. |
| `expected_degree` | 2.0 | expected degree of the X-X DAG |
| `graph` | `er` | `er` or `sf` (scale-free) |
| `mechanism` | `linear` | `linear`, `additive`, `mlp`, `nonadditive` or `pnl` (shared by H → X and X → X) |
| `noise` | `gaussian` | `gaussian`, `laplace`, `student3` or `uniform` |
| `noise_frac` | 0.5 | share of each variable's variance due to its own noise |
| `hidden_strength` | 1.0 | multiplies the confounders' effect |
| `n_envs` | 10 | number of levels of u |
| `env_strength` | `medium` | `none`, `weak`, `medium` or `strong`: how much u changes its targets |
| `modulation` | `variance` | `variance` (identifiable recipe, zero linear u-H correlation), `mean` (non-identifiable for a Gaussian prior) or `both` |
| `u_role` | `A` | causal role of u, below |

| `u_role` | meaning | what to expect |
|---|---|---|
| `A` | u → H only | the iVAE setting |
| `B` | u → H and u → X | u is also a confounder of X. Try `condition_on_u: true`. |
| `C` | u is a child (collider) of H and of one X | invalid auxiliary variable |
| `D` | u → X only | the iVAE has nothing to identify |
| `E` | H is almost a function of u | conditioning on u alone deconfounds (CD-NOD) |
| `xfunc` | u is a noisy copy of one X | negative control |
| `irrelevant` | u is independent noise | negative control |

### 3.2 `proxies`: the latent blocks (`ProxySpec`)

| field | values | notes |
|---|---|---|
| `kind` | `none`, `oracle`, `noisy_oracle`, `xproj`, `pca`, `vae`, `ivae` | `oracle`, `noisy_oracle` and `xproj` use the truth: they are references, not methods |
| `k` | int, or `q`, `q-1`, `q+2`, ... | latent dimension, relative to the true q. `xproj` always uses q. |
| `encoder` | `insample`, `crossfit`, `lpo_blocks`, `lpo_exact` | see below; ignored by `none`, `oracle` and `noisy_oracle` |
| `transform` | `none`, `rotate`, `nonlinear` | invertible re-mixing of ẑ, applied after encoding (RQ3) |
| `r2` | float | `noisy_oracle` only: target R²(H_k given ẑ_k) |
| `folds` | 5 | `crossfit` only |
| `blocks` | 5 | `lpo_blocks` only. The number of encoders is blocks + blocks·(blocks−1)/2 (15 for 5). |
| `preset` | `fast` | `vae`/`ivae`: a training preset from `cei_ivae.failure_modes.grid.BUILTIN_PRESETS` (`fast`, `base`, `small`, `large`, ...) |
| `model`, `training` | dict | `vae`/`ivae`: overrides of `IVAEConfig` and `TrainConfig`, e.g. `training: {epochs: 300}` |
| `allow_expensive` | false | needed for `lpo_exact` with a neural encoder (one model per pair) |

**Proxy kinds**

| kind | what it is | why it is in the study |
|---|---|---|
| `none` | no proxy | naive discovery; the baseline of every gain |
| `oracle` | the true H. With k > q, pure-noise columns are appended; with k < q, columns are dropped. | ceiling |
| `noisy_oracle` | H + independent noise at a chosen R² | proxy quality is fixed and the proxy is **not** a function of X, so this is mechanism 1 alone |
| `xproj` | best linear function of X for H (in-sample OLS on the truth) | a perfect linear encoder, so the only failure left is that the proxy is a function of X |
| `pca` | top-k principal components | the linear twin of augmentation (Frot et al.) |
| `vae` | plain VAE | non-identifiable control |
| `ivae` | iVAE with the world's u | the method under study |

**Encoder variants**

| encoder | rows used to fit | features used for the test of (X_i, X_j) |
|---|---|---|
| `insample` | all | all (the current pipeline) |
| `crossfit` | the other K−1 folds. Each fold is mapped linearly onto the coordinates of the first fold's model. | all |
| `lpo_blocks` | all | all except the feature block(s) of X_i and X_j |
| `lpo_exact` | all | all except X_i and X_j |

Leave-pair-out removes the **direct** dependence of ẑ on the tested pair. The block can still depend on X_i through X_i's descendants, which carry X_i's noise. That residual leakage is measured (`leak_edges`) and is part of RQ2.

### 3.3 `discovery`: learners and CI tests

| field | default | notes |
|---|---|---|
| `learner` | `[pc_always]` | `pc_always` (any proxy, any test), `pc_nodes`, `fci_nodes` or `ges_nodes`. The last three need a pair-independent proxy, so no `lpo_*` encoders. |
| `ci_test` | `[fisherz]` | `fisherz`, `gcm` (random-Fourier-feature regressions) or `kci` (slow). Node learners accept `fisherz` and `kci`. GES uses BIC and runs once. |
| `alpha` | `[0.01]` | test level |
| `condition_on_u` | `[false]` | `pc_always` only: also condition every test on one-hot u (u as a context variable) |
| `max_k` | 3 | maximum conditioning-set size (besides the block) |
| `max_samples` | 1000 | rows used by `gcm` and `kci` |
| `regressor` | `rff` | `gcm` regressions: `rff` or `linear` |
| `timeout` | null | seconds per learner run. A run that hits it is recorded with `timeout = True`. |
| `use_tiers` | true | node learners: latents before X |

### 3.4 `diagnostics`: ground-truth-free signals (plus leakage)

| name | columns | meaning |
|---|---|---|
| `spectrum` | `spec_top1`, `spec_n_spikes`, `spec_excess` (and `*_naive`) | eigenvalues of the correlation of X's residuals given ẑ (out-of-fold, each X_j regressed on the block that excludes it), compared with the Marchenko-Pastur edge |
| `copy` | `copy_r2_max`, `copy_r2_mean` | largest corr(ẑ_l, X_j)²: copy-like latents delete edges |
| `factorization` | `fact_abs_corr`, `fact_reject_rate` | are the latents independent given u, as the prior assumes? |
| `ux` | `ux_reject_rate` | share of X_j whose residual given ẑ still depends on u (mean or variance) |
| `elbo` | `heldout_neg_elbo` | held-out negative ELBO (vae/ivae) |
| `edge_growth` | `eg_edges_25`, `eg_edges_50`, `eg_edges_100`, `eg_slope` | edges found by pc_always + Fisher-z on 25, 50 and 100 % of the rows (costly: three extra PC runs) |
| `leakage` | `leak_edges`, `leak_nonadj` | **uses the truth**: R²(ẑ given H, X_i, X_j) − R²(ẑ given H), for true edges and non-adjacent pairs |

---

## 4. Running

```bash
python scripts/proxy_sweep.py --config CONFIG --dry-run                 # count jobs, by proxy kind/encoder
python scripts/proxy_sweep.py --config CONFIG --workers 8               # run (resumes if interrupted)
python scripts/proxy_sweep.py --config CONFIG --workers 8 --limit 10    # the 10 most expensive jobs first
python scripts/proxy_sweep.py --config CONFIG --match "_ivae_"          # only jobs whose id matches a regex
python scripts/proxy_sweep.py --out results/proxy/NAME --collect        # rebuild runs.csv from finished parts
```

* **Resuming.** Finished jobs are skipped, so you can stop with Ctrl-C and relaunch, or add values to a config and relaunch: only the new jobs run.
* **Failures.** A failing job writes its traceback to `errors/<job_id>.txt`, and the sweep goes on.
* **Parallelism.** Each worker is one process with one thread. Use at most the number of cores. On a laptop, leave one or two free.
* **On the cluster.** Split a sweep with `--match`, for example one job array task per data seed with `--match "_s3_"`. Each task writes its own parts into the same output directory, and `--collect` assembles them at the end.

**Compute guide** (Apple M-series, one core per job, `fast` preset):

| job | time |
|---|---|
| linear proxies (`none`, `oracle`, `noisy_oracle`, `xproj`, `pca`, any encoder) at d ≤ 30 | about a second |
| one iVAE fit at N = 5000, d = 30 | tens of seconds |
| `crossfit` with K = 5 | 5 fits |
| `lpo_blocks` with 5 blocks | 15 fits |
| `gcm` tests | roughly 10 to 100 × Fisher-z |

Section 8 gives the measured times of the starter configs.

### Output directory

```text
results/proxy/<name>/
├── config.yaml        the expanded config that was run
├── jobs.csv           every job of the config (job_id, dataset_id, kind, encoder, model_seed)
├── parts/<job_id>.csv one file per finished job (one row per learner run)
├── adj/<job_id>.npz   estimated X-X graphs, keyed "<learner>|<ci_test>|<alpha>|<condition_on_u>"
├── errors/            tracebacks of failed jobs
└── runs.csv           all parts concatenated (written at the end of a run, or by --collect)
```

### Main columns of `runs.csv`

| group | columns |
|---|---|
| world | `dataset_id`, `data_seed`, every `ProxyDataConfig` field, `q`, `desc_*` (e.g. `desc_r2_h_given_x`: how linearly recoverable H is from X; `desc_n_bidirected`: confounded pairs) |
| proxy | `proxy` (label), `kind`, `k_requested`, `k`, `encoder`, `transform`, `r2_target`, `preset`, `model_seed`, `proxy_seconds` |
| proxy quality | `span_r2` = **R²(H given ẑ)**, `span_r2_min`, `z_from_h_r2`, `mcc`, `mcc_spearman`, `leak_edges`, `leak_nonadj` |
| learner | `learner`, `ci_test`, `alpha`, `condition_on_u`, `seconds`, `timeout`, `learner_n_tests`, `learner_n_bidirected` (FCI) |
| X-X graph | `proj_f1`, `proj_precision`, `proj_recall`, `proj_shd`; **`proj_fn` (missed edges)**; **`proj_fp` (spurious edges)** = `spurious_confounded` + `spurious_other`; `frac_confounded_pairs_linked`; `proj_orient_*`; `dag_*` (direct edges only); `mag_f1` (best achievable from X alone) |
| footprints | `fp_precision`, `fp_recall`, `fp_f1`, `fp_n_edges` |
| diagnostics | `spec_*`, `copy_*`, `fact_*`, `ux_reject_rate`, `heldout_neg_elbo`, `eg_*` |

The target graph is the **latent projection** over X. Here the confounders are roots, so its directed part is the X-X DAG. A spurious edge between two variables that share a confounder is counted in `spurious_confounded`.

---

## 5. Analysing

```python
from cei_ivae.proxy import analysis as A
df = A.load_runs("results/proxy/rq1_residual_confounding")
df = A.add_gain(df, ["proj_f1", "proj_fp", "proj_fn"])     # gain_* = value - value of kind "none" on the same world/learner/test/alpha
A.summarize(df, by=["n_samples", "proxy"], metrics=["proj_fp", "spurious_confounded"])
A.matched(df, match_on="span_r2", groups="kind", metric="proj_f1")       # compare proxies at matched R²(H|ẑ)
A.predictive_validity(df[df.kind != "none"], ["spec_excess", "eg_slope"], target="gain_proj_f1", group="mechanism")
A.plot_metric(df, x="n_samples", y="spurious_confounded", hue="proxy", logx=True, learner="pc_always")
A.edge_stability("results/proxy/NAME", job_ids, "pc_always|fisherz|0.01|0")   # edge frequencies across seeds
```

From the shell:

```bash
python scripts/proxy_summary.py --out results/proxy/NAME --by n_samples proxy --metrics proj_fp spurious_confounded
python scripts/proxy_summary.py --out results/proxy/NAME --where "learner == 'pc_always'" --validity spec_excess eg_slope
```

---

## 6. Using the tools outside a sweep

```python
from cei_ivae.proxy import ProxyDataConfig, make_dataset, ProxySpec, build_proxy, CITester, pc_always, x_graph_metrics

ds = make_dataset(ProxyDataConfig(n_observed=10, hidden_children=2, n_samples=5000), seed=0)
prov = build_proxy(ProxySpec(kind="ivae", k="q", encoder="lpo_blocks"), ds.X, ds.U, ds.H, seed=0)
res = pc_always(CITester(ds.X, prov, method="fisherz"), alpha=0.01, max_k=3)
print(x_graph_metrics(ds.truth, res)["proj_fn"], res.footprints)

Z = prov.get(prov.pair_key(0, 1))    # the block the test of (X1, X2) conditions on
```

`ds.truth` is a `cei_ivae.synthetic.evaluate.Truth`. Its fields:

| field | content |
|---|---|
| `D` | directed part of the latent projection (the X-X DAG here) |
| `B` | bidirected part (confounded pairs) |
| `H` | values of the hidden confounders |
| `hidden_children` | the true footprints |

---

## 7. Extending

| to add | where | how |
|---|---|---|
| a proxy kind | `encoders.py` | add the name to `KINDS`; fill `_fit` (fit on given rows, return `encode(X, U)`) or `_compute` |
| an encoder variant | `encoders.py` | define its keys in `pair_key`, `node_key` and `all_keys` |
| a CI test | `citests.py` | write `fn(x, y, W) -> p-value` and register it in `_NONPAR` |
| a learner | `learners.py` + `sweep.run_job` | return a `LearnerResult` (adj over X, footprints) |
| a diagnostic | `diagnostics.py` | write `fn(X, U, u, provider) -> dict` and register it in `DIAGNOSTICS` |
| a data knob | `generator.py` | add a field to `ProxyDataConfig` (and to `cei_ivae.synthetic.scm` if it changes the SCM) |

Rules for shared code:

* Changes to `src/cei_ivae/proxy/` that everyone relies on, such as metric definitions, defaults or the generator, go through a merge request to `main`.
* Add a test in `tests/test_proxy.py` for each change.
* Never change the meaning of an existing column; add a new one instead.

---

## 8. Starter configs

| config | for | jobs | measured time |
|---|---|---|---|
| `smoke.yaml` | checking the installation | 16 | ~5 s (4 workers) |
| `rq1_residual_confounding.yaml` | RQ1: spurious edges vs N at fixed R²(H given ẑ) | 480 | ~1.5 min (8 workers) |
| `rq2_leave_pair_out.yaml` | RQ2: leave-pair-out vs in-sample vs cross-fitted encoders | 550 | ~6 min (8 workers) |
| `rq3_invariance.yaml` | RQ3: matched R², invariance transforms, Fisher-z vs GCM | 320 | ~16 min (8 workers; GCM dominates) |
| `rq4_diagnostics.yaml` | RQ4: predictive validity of ground-truth-free signals | 600 | ~3.5 min (8 workers) |
| `minimal_experiment.yaml` | the full design of the research plan, for reference (about 1.2 million jobs; do not run whole) | | |

The starter configs are starting points. Change the grids, add proxies and seeds: the scaffolding is meant to be edited.
