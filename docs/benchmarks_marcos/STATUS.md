# Benchmark batch (Marcos): status

Batch: B01, G01, G04, P03, B06, B09. Done so far: B01, G01, G04, P03, B09 (B06 not started).
Last update: 25 Nov 2026 (full runs: experiment C with 10 seeds on B01, G01 and G04, experiment D on all 46 G01 graphs, pipeline with RCIT on P03 and
B09).
Branch `experiments/marcos`, built on top of `experiments/chris` (it reuses `cei_ivae.synthetic`).

## 1. What was done

1. **Conversion of B01, G01 and G04** to the format of Chris's generic synthetic study
   (`src/cei_ivae/benchmarks/`). Every dataset is a CSV, a sidecar YAML and a `truth/<name>_truth.npz`
   with the same keys as `cei_ivae.synthetic`. So the grid runner, `cei_ivae.synthetic.evaluate.Truth`,
   its scores and its baselines work on these data without any change. The sidecars list the observed
   variables explicitly and set `aux_candidates: []`, because none of these datasets has an auxiliary
   variable u.
2. **Masking** of root nodes that have at least 2 children (`--mask-k 1 2`), with the latent projection as
   the reference. Masked datasets go to `<ID>/mask<k>/`, so that each folder runs with a grid whose
   `fixed:k` matches.
3. **Two new scores** (`cei_ivae.benchmarks.evaluate`):
   * `cpdag_*`: orientation judged against the **CPDAG** instead of the DAG. PC cannot orient an edge that
     no conditional independence decides. For example, for the chain a → b → c it returns a – b – c.
     `dag_orient_acc` counts these two edges as not correct (0/2). `cpdag_orient_acc` counts them as
     correct (2/2).
   * `convention_check`: checks on the data whether `A[i,j] = 1` means i → j. Pairs that the graph says
     are independent should have a partial correlation close to 0.
4. **Experiment A**: naive PC (and FCI) on the full graphs, with no hidden variable, Fisher-z,
   α ∈ {0.001, 0.01, 0.05}.
5. **Experiment A, non-linear CI test**: the same with RCIT. KCI turned out to be infeasible on a laptop:
   more than 9 minutes for a single B01 graph with 500 rows.
6. **Experiment C on B01**: 54 root-masked datasets (28 with k = 1 and 26 with k = 2, at most 3 root choices
   per graph). On each: the pipeline (VAE, u = none, k = true or chosen by ELBO, 10 seeds,
   α ∈ {0.01, 0.05}; 2 160 runs) and Chris's reference methods (naive PC, FCI, oracles). The same on G01
   (135 datasets, Fisher-z and RCIT, 10 800 runs) and G04 (1 dataset, 80 runs).
7. **Windows fixes in Chris's code.** In `cei_ivae.synthetic.evaluate._capped`, `signal.SIGALRM` does not
   exist on Windows, so `evaluate_synthetic.py` crashed with its default `--method-timeout 900`. On Windows
   the methods now run uncapped, with a warning. `scripts/run_corpus_parallel.py` called `nice`, which does
   not exist on Windows. It now uses a below-normal priority class there. Nothing changes on Linux.

## 2. Checks on the data

| | B01 SynTReN | G01 GraN-DAG ER-GP | G04 CSuite large_backdoor |
|---|---|---|---|
| graphs × n × p | 10 × 500 × 20 | 50 × 1000 × 10 | 1 × 2000 × 9 |
| true edges (mean) | 23.5 | 9.5 | 9 |
| CPDAG(DAG) equal to the shipped CPDAG | 10/10 | 50/50 | (none shipped) |
| convention: data agree with i → j | 10/10 | 43/50 (4 reversed, 3 undetermined) | 1/1 |
| mean \|partial corr\| on pairs independent if i → j / if j → i | 0.15 / 0.70 | 0.04 / 0.16 | 0.04 / 0.07 |
| graphs with dependent roots (\|Spearman\| > 0.5) | **10/10** | 0/50 | 0/1 |

The convention is the same for a whole archive. The 4 reversed G01 graphs come from the linear test,
which reads the non-linear (Gaussian-process) mechanisms badly. The other 43 graphs are clear.

## 3. Experiment A: PC alone on the full graphs (Fisher-z)

Means over graphs. Skeleton scores are against the reference DAG. `cpdag_orient_acc` is computed on the
true positives.

| data | α | precision | recall | **F1** | edges found / true | orient. vs DAG | orient. vs CPDAG |
|---|---|---|---|---|---|---|---|
| B01 | 0.001 | 0.31 | 0.37 | **0.34** | 27.2 / 23.5 | 0.23 | 0.46 |
| B01 | 0.01  | 0.30 | 0.41 | **0.34** | 31.6 / 23.5 | 0.34 | 0.37 |
| B01 | 0.05  | 0.29 | 0.45 | **0.35** | 36.7 / 23.5 | 0.39 | 0.36 |
| G01 | 0.001 | 0.79 | 0.64 | **0.70** | 7.6 / 9.5 | 0.40 | 0.61 |
| G01 | 0.01  | 0.74 | 0.68 | **0.70** | 8.6 / 9.5 | 0.41 | 0.60 |
| G01 | 0.05  | 0.68 | 0.72 | **0.69** | 9.8 / 9.5 | 0.42 | 0.57 |
| G04 | 0.001 | 0.90 | 1.00 | **0.95** | 10 / 9 | 0.56 | 0.67 |
| G04 | 0.01  | 0.75 | 1.00 | **0.86** | 12 / 9 | 0.00 | 0.33 |
| G04 | 0.05  | 0.69 | 1.00 | **0.82** | 13 / 9 | 0.22 | 0.22 |

FCI gives the same skeleton F1 as PC, within ±0.01.

**With a non-linear CI test (RCIT)**, at the same α values:

| data | F1 Fisher-z | F1 RCIT | precision RCIT | orient. vs CPDAG, RCIT | seconds per graph, RCIT |
|---|---|---|---|---|---|
| B01 | 0.34–0.35 | 0.25–0.34 | 0.41–0.43 | 0.53–0.57 | 110–210 |
| G01 | 0.69–0.70 | **0.83–0.91** | 0.98–0.99 | 0.71–0.85 | 4–5 |
| G04 | 0.82–0.95 | **0.94–1.00** | 1.00 | 0.88–1.00 | 6–7 |

On G01 and G04 the error came from the test. Fisher-z only sees linear dependence and misses the
Gaussian-process mechanisms. On B01 non-linearity is not the explanation: RCIT does not improve F1.

## 4. Experiment C: pipeline on root-masked B01

One or two root nodes (with at least 2 children) are removed from the data and become hidden
confounders with a known truth. Target: the latent projection over the remaining genes. Pipeline:
VAE (u = none, since B01 has no u), then PC on [ẑ, x] with Fisher-z. Means over datasets, α = 0.01
(α = 0.05 gives the same picture). Pipeline runs are averaged over **10 seeds** within each dataset
(the first version of this section used 3 seeds; the picture is the same, the numbers moved by ≤ 0.015).

| method | k = 1: F1 | recall | confounded pairs linked | k = 2: F1 | recall | confounded pairs linked |
|---|---|---|---|---|---|---|
| naive PC on x | **0.311** | 0.46 | 0.46 | **0.266** | 0.50 | 0.40 |
| FCI on x | 0.310 | 0.45 | 0.46 | 0.268 | 0.49 | 0.40 |
| oracle PC on [H, x] | 0.316 | 0.45 | 0.37 | 0.277 | 0.47 | 0.31 |
| oracle on [H + noise (r = 0.95), x] | 0.313 | 0.46 | 0.45 | 0.275 | 0.50 | 0.33 |
| oracle on [best linear f(x) for H, x] | 0.292 | 0.39 | 0.31 | 0.250 | 0.40 | 0.25 |
| pipeline, k = true | 0.291 | 0.38 | 0.36 | 0.214 | 0.32 | 0.24 |
| pipeline, k by ELBO | 0.248 | 0.31 | 0.30 | 0.215 | 0.33 | 0.25 |

Paired with naive PC on the same dataset (28 + 26 datasets from 10 graphs), α = 0.01:

| | k = 1: mean ΔF1 | pipeline wins | k = 2: mean ΔF1 | pipeline wins |
|---|---|---|---|---|
| pipeline, k = true | −0.021 (p = 0.06) | 43 % | −0.052 | 19 % |
| pipeline, k by ELBO | −0.064 | 4 % | −0.051 | 15 % |

With 10 seeds, the pipeline with the true k and **one** hidden node is close to a tie with naive PC (−0.02,
p = 0.06, wins in 43 % of datasets). With two hidden nodes, or with k by ELBO, it clearly loses. The other
Wilcoxon p-values are below 0.001, but the datasets come from only 10 graphs and are not independent, so the
p-values overstate the evidence.

Mean latent quality: MCC 0.67 (k = true) and 0.92 (ELBO) for k = 1; span R² 0.60 and 0.90. ELBO picks k = 2.8
for 1 hidden node and 2.9 for 2.

What this shows, in plain words:

* **The pipeline removes confounded links, but it removes true edges at the same time.** It links fewer
  confounded pairs than naive PC (0.35 against 0.46), but its recall drops from 0.46 to 0.37, and F1 goes
  down. This is the "thinning" that Chris found on his synthetic generator, now on data from another
  simulator.
* **The same thing happens with a perfect linear encoder.** The best linear function of x for H behaves like
  the pipeline: F1 0.29, recall 0.39. So the problem is not a badly trained VAE. Conditioning on anything
  computed from x erases true edges. This replicates Chris's finding 3.
* **A better latent does not give a better graph.** k by ELBO recovers H better (MCC 0.90 against 0.66) and
  gives a worse graph (F1 0.25 against 0.29). This replicates Chris's finding 6.
* **B01 is a weak test bed for masking.** Even the true H barely helps PC (F1 0.311 → 0.316). PC on B01 is
  so poor in the first place (section 3) that hidden confounding is not the bottleneck. In 44 of the 54
  datasets, the masked root can be recovered almost exactly from the observed genes (R²(H | x) ≥ 0.9),
  because B01 roots come in near-identical pairs (section 5). Splitting by this did not change the result.

## 4b. Experiment C on root-masked G01, with Fisher-z and RCIT

Same protocol as on B01, full version: up to 3 root choices per graph, **135 datasets** (85 with k = 1 from
46 graphs, 50 with k = 2 from 29 graphs), **10 seeds**. The pipeline's PC step runs with Fisher-z and with RCIT
on the same trained VAEs (10 800 runs). Each pipeline is compared with naive PC using **the same test**.
Values at α = 0.01, 1 hidden node (α = 0.05 gives the same picture). The reduced run (75 datasets, 3 seeds)
gave the same conclusions.

| method | Fisher-z: F1 | recall | confounded pairs linked | RCIT: F1 | recall | confounded pairs linked |
|---|---|---|---|---|---|---|
| naive PC on x | **0.64** | 0.64 | 0.59 | **0.81** | 0.78 | 0.62 |
| oracle PC on [H, x] | 0.65 | 0.63 | 0.47 | **0.85** | 0.76 | **0.03** |
| pipeline, k = true | 0.58 | 0.53 | 0.49 | 0.75 | 0.69 | 0.55 |
| pipeline, k by ELBO | 0.49 | 0.40 | 0.34 | 0.66 | 0.57 | 0.42 |

Paired with naive PC (same test), α = 0.01:

| | k = 1: ΔF1 Fisher-z | wins | ΔF1 RCIT | wins | k = 2: ΔF1 Fisher-z | wins | ΔF1 RCIT | wins |
|---|---|---|---|---|---|---|---|---|
| pipeline, k = true | −0.060 | 13 % | −0.057 | 24 % | −0.109 | 8 % | −0.096 | 12 % |
| pipeline, k by ELBO | −0.155 | 8 % | −0.143 | 7 % | −0.137 | 10 % | −0.102 | 10 % |

Latent quality is poor: span R² 0.09 (k = true) and 0.21 (ELBO) for one hidden node; MCC 0.19 and 0.34.

What this shows, in plain words:

* **G01 is a good test bed, unlike B01.** With RCIT, the true H would remove almost all confounded links
  (from 0.62 to 0.03) and raise F1 from 0.81 to 0.85. There is something to gain, and a perfect proxy gains it.
* **With Fisher-z, even the true H does not deconfound** (0.59 → 0.47 linked). A linear test cannot remove a
  non-linear confounding effect by conditioning. On non-linear data the pipeline cannot work with Fisher-z,
  whatever the quality of the latents.
* **The pipeline still loses to naive PC with both tests.** It removes some confounded links, but it loses
  more true edges. RCIT shrinks the loss slightly without reversing it. Two hidden nodes cost about twice as
  much as one.
* **Here the latents are the bottleneck, not only over-conditioning.** We measured how much of H any encoder
  could recover from x. A linear regression trained on the true H reaches R² 0.40 on average. A random forest
  (cross-validated) reaches 0.55. A masked root with 2–3 children leaves only a partial trace in its children.
  The VAE, which never sees H, reaches 0.09–0.25. On B01 the same ceiling is 0.95.
* **The two benchmarks show the two known failure mechanisms** (docs/PIPELINE.md §5). On B01, H is almost
  fully recoverable (R² 0.95), yet conditioning on ẑ = g(x) erases true edges: *ẑ is computed from the tested
  variables*. On G01, ẑ is a poor proxy of H: *residual confounding*.
* **k by ELBO is again the worst option.** It picks about 3 latents for 1 hidden node and loses the most F1.

## 4c. Do no-truth signals predict when the pipeline works?

Unit: one pipeline setting on one dataset (dataset × k rule × α × CI test), averaged over its 10 seeds.
1 296 settings: 216 on B01, 1 080 on G01 (full runs; the first version used 816 settings and 3 seeds). The
pipeline beats naive PC (same test) in only **14.7 %** of them. Signals are computed without the truth (`cei_ivae.benchmarks.signals`,
`scripts/benchmark_signals.py`):

* seed agreement: skeleton Jaccard and latent agreement between seeds;
* graph: pipeline edges / naive edges, share of undirected edges;
* model: held-out −ELBO per variable, active units, latent correlations;
* data: n/p, near-determinism, non-linearity gap.

Strongest signals (Spearman ρ; AUC for "beats naive"):

| signal | ρ with ΔF1 (pooled / B01 / G01) | AUC "beats" (pooled) | ρ with span R² (pooled / B01 / G01) |
|---|---|---|---|
| seed agreement of the skeleton (Jaccard) | **+0.56** / +0.22 / **+0.59** | 0.69 | −0.03 / −0.04 / −0.34 |
| pipeline edges / naive edges | **+0.57** / +0.26 / **+0.64** | 0.70 | −0.29 / +0.09 / −0.35 |
| share of undirected edges | +0.45 / +0.34 / +0.48 | 0.66 | −0.23 / −0.15 / −0.29 |
| held-out −ELBO per variable | +0.07 / +0.36 / +0.26 | 0.56 | **−0.38 / −0.58** / −0.03 |
| seed agreement of the latents (MCC) | +0.26 / +0.12 / +0.24 | 0.59 | −0.14 / −0.04 / **−0.39** |
| number of latents | −0.36 / −0.29 / −0.39 | 0.33 | +0.40 / +0.21 / +0.47 |

(An AUC below 0.5 means "the lower the signal, the more often the pipeline wins": fewer latents, more wins.)

A depth-2 decision tree predicting "beats naive" reaches a balanced accuracy of 0.62 with GroupKFold by
graph. Its splits are skeleton seed agreement, the edge ratio and the number of latents. Trained on B01
and tested on G01 it reaches 0.62, and the reverse gives 0.51. Chance is 0.50. With 10 seeds instead of 3 the
seed-agreement signals got a little stronger (Jaccard AUC 0.64 → 0.69), as expected from a less noisy estimate.

What this shows, in plain words:

* **No signal tells us yet when the pipeline *helps*.** The best signals predict how much it *loses*. The
  two strongest ones are partly mechanical: when the pipeline keeps almost all of naive PC's edges
  (edge ratio close to 1) and gives the same graph whatever the seed, it barely differs from naive PC, so
  it barely loses. That is useful as a warning ("the latents are changing the graph a lot and unstably:
  do not trust them"), but it is not a sign of deconfounding.
* **The held-out ELBO says something about the latents on B01 only.** A lower −ELBO goes with latents that
  carry more of H on B01 (ρ = −0.58), not on G01 (−0.03), and not on the derived data of section 4f either. It
  does not translate into a better graph (finding of section 4).
* **Stable latents are not correct latents.** On G01, latents that agree across seeds carry *less* of H
  (ρ = −0.40). A plausible reading: a stable solution is the dominant direction of x (like a first principal
  component), and the dominant direction is not the hidden root.
* **Pooled correlations with data descriptors are misleading.** Near-determinism and the non-linearity gap
  correlate strongly with span R² when B01 and G01 are pooled (|ρ| ≈ 0.5), but almost not within each
  benchmark. They tell the two benchmarks apart, not the good cases from the bad ones. This is why the
  validation splits by graph and by benchmark.
* **Transfer works in one direction only.** B01 → G01 gives 0.62, G01 → B01 gives 0.51, which is chance.

## 4d. Why does PC fail on B01? Near-determinism

* In B01, a median of 8 of the 20 genes are an almost exact linear function of the other genes
  (R² > 0.95). In G01 there are none. Correlation matrices on B01 are badly conditioned.
* Direct test: remove these near-deterministic genes, run naive PC on the rest, and score against the
  right target for the kept genes (the MAG skeleton, since removed genes become hidden). Mean F1 is
  **0.54**, against 0.48 when the same number of random genes is removed. It is better in 7 of the 10
  graphs and tied (±0.01) in the other 3.
* Within B01, naive F1 is weakly lower on graphs with more near-deterministic genes (ρ = −0.36 over
  10 graphs).
* Verdict: near-determinism is part of the explanation (about +0.06 F1). It is not the whole story.
  Together with the missing common cause of the roots (+0.05, section 5), it accounts for less than half
  of the gap with G01.

## 4e. Stress tests: P03 (real physics, time series) and B09 (cyclic network)

Each is scored in its own category and never pooled with the exact-DAG benchmarks.

**Conversion choices.**

* **P03** (`physical_model`). Causal Chambers wind tunnel, about 6.6 Hz over 13 h. The fan loads are redrawn
  every 100 rows (15 s), so there are about 1 980 load regimes. Within a regime, sensors are strongly
  autocorrelated (0.9 at a lag of 10 rows). We keep **one sample per regime: the mean of its last 10 rows**,
  once the sensors have settled. This gives 1 978 nearly independent samples, which is what a static PC
  assumes. Only the 12–13 variables that vary are kept. The 19–20 others are constant settings, so
  restricting the graph to the varying ones is exact. Two experiments: `random_loads_intake` (g01) and
  `random_loads_both` (g02). In g02 **both fan loads are identical in 100 % of regimes** (one random draw
  drives both fans), so they are merged into one node `load_in=load_out`. Two identical variables would
  break faithfulness. The reference is a star: the load causes 8 sensors, and 3 variables are isolated.
* **B09** (`cyclic`). BEELINE GSD, 2 000 cells × 19 genes (transposed). 79 unique links, of which 3 are
  self-loops (removed) and 18 are 2-cycles (mutual regulation). Orientation is not scored. The cells come from
  two trajectories, and that label is kept as a non-node column (a possible u, to be treated as a
  hypothesis).

**Naive PC (experiment A).**

| | F1 Fisher-z | F1 RCIT | edges found / true |
|---|---|---|---|
| B09 | 0.42–0.44 | 0.20–0.30 | 32 / 58 (Fisher-z) |
| P03 | 0.26–0.33 | 0.07–0.16 | 10–14 / 8 (Fisher-z) |

Unlike on G01, RCIT does worse here, and it is slow (100–160 s per graph on B09).

**P03 has a hidden common cause that the reference omits: the atmosphere.** The four pressure sensors are
correlated at 0.99–0.999, because they all follow the atmospheric pressure, which drifts over the 13 h. PC
links the pressures to each other (4–6 "false" edges) and misses every load → pressure edge: the fan's
effect is tiny next to the drift. When the reference is augmented with one hidden cause of the four pressure
sensors (its MAG skeleton), naive PC's F1 rises from 0.30 to 0.54 (g01) and from 0.21 to 0.64 (g02).

**Pipeline (VAE, u = none, Fisher-z, 3 seeds; `configs/grids/bench_full.yaml`).**

| dataset | target | naive PC | pipeline k = 1 | pipeline k by ELBO |
|---|---|---|---|---|
| B09 | reference | **0.42** | 0.39 | 0.38 |
| P03 g01 | reference | 0.30 | 0.31 | **0.32** |
| P03 g01 | reference + atmosphere | 0.54 | 0.55 | **0.57** |
| P03 g02 | reference | **0.21** | 0.16 | 0.12 |
| P03 g02 | reference + atmosphere | **0.64** | 0.57 | 0.60 |

(F1 at α = 0.01; α = 0.05 gives the same picture.)

**The same with RCIT** (pipeline PC step and naive PC both with RCIT, same trained VAEs; α = 0.01):

| dataset | target | naive PC | pipeline k = 1 | pipeline k by ELBO |
|---|---|---|---|---|
| B09 | reference | **0.25** | 0.10 | 0.07 |
| P03 g01 | reference | **0.13** | 0.00 | 0.00 |
| P03 g01 | reference + atmosphere | **0.55** | 0.47 | 0.46 |
| P03 g02 | reference | 0.00 | 0.00 | 0.00 |
| P03 g02 | reference + atmosphere | **0.57** | 0.54 | 0.53 |

With RCIT the graphs are very sparse (B09: 5–7 edges for the pipeline against 58 true ones), and the pipeline
loses everywhere at α = 0.01. At α = 0.05 it is level on P03 (e.g. g02 + atmosphere: 0.65 against 0.64). RCIT is
not the right test for these two datasets, with or without latents.

**What the latents learned on P03.**

* With k = 1, the single latent is a copy of the **fan load** (its neighbours are the load, current and rpm).
  That variable is already observed, so the latent brings nothing new. Its |corr| with the barometer is 0.02
  in 4 of the 6 seeds and 0.41–0.48 in the other 2: one latent does not reliably pick the atmosphere.
* With k chosen by ELBO (3–5), one latent **is the atmosphere**: |corr| with the ambient barometer 0.97–0.99,
  learned without any hint. Yet the graph does not change: the pressure–pressure edges stay (4/6 and 6/6) and
  no load → pressure edge appears (0/3). The barometer is itself an observed variable, so a latent that copies
  it gives PC nothing it did not already have. On top of that, the pressures are near-deterministic copies of
  each other, the same problem as on B01.
* **A possible no-truth signal follows**: a latent that is almost identical to an observed variable
  (max |corr(ẑ, x_j)| ≈ 1) is redundant and cannot deconfound anything. It costs nothing to compute.

**Verdict.** On these stress tests the pipeline with Fisher-z is roughly level with naive PC: slightly better
on P03 g01 (+0.02), worse on P03 g02 and on B09. With RCIT it is worse everywhere. P03 is the first real data set where a latent recovers an
interpretable physical factor. That is useful for the "semantic" track and for validating latents, but it
did not improve the graph.

## 4f. Experiment D: the pipeline in its defensible regime, with a real u (DERIVED DATA)

Motivated by Chris's literature review ("Auxiliary variables make or break iVAE discovery", 24 Nov 2026).
According to the review, iVAE + PC is defensible only if three conditions hold. First, the latents are pure
confounders, independent given u, and u modulates them. Second, u is a context node of PC. Third, the CI
tests are non-parametric. Experiments A–C met none of the last two conditions. Three additions make the
test possible:

1. **u as a PC context node** (CD-NOD style): `discover(..., context=...)` and a grid axis `pc.u_node`.
   u enters as one segment-index node in a first tier that nothing can cause. The default is off, and the run
   ids of older grids are unchanged.
2. **Derived multi-environment data** (`cei_ivae.benchmarks.derived`, `scripts/make_derived_benchmarks.py`).
   We keep the G01 DAG and the same hidden root as in experiment C, and redraw the data (linear mechanisms,
   2 000 rows) so that the root's noise changes across 10 environments: `variance`-only modulation (the
   canonical identifiable recipe) or `mean`-only (provably not identifiable). The u candidates are `env`
   (true), `env_coarse` and `batch` (random, a negative control). Reference type: `derived_dag`.
3. **New no-truth signals** (`cei_ivae.benchmarks.signals`):
   * `lambda_min_snr_var` / `_mean`: how much u modulates the latents' variance / mean, relative to sampling
     noise. This is an estimate of iVAE's sufficient-variability condition; ≈ 1 means no modulation.
   * `zz_ci_reject_rate`: share of latent pairs still dependent given u (the iVAE prior says 0).
   * `redundancy_max`: max |corr(ẑ, x_j)|, i.e. whether a latent just copies an observed variable.

**Full run:** 46 G01 graphs × 2 modulations = 92 datasets. The runs cross u ∈ {none, env, batch}, k = 1
(true), 3 seeds, Fisher-z / RCIT, and u node on / off: 30 runs per dataset, 2 760 runs. The k = 2 arm was
dropped after the pilot (4 graphs, 240 runs), where one latent too many cost 0.1 to 0.3 F1. F1 at α = 0.01,
mean over the 46 graphs:

| method | variance-modulated (Fisher-z / RCIT) | mean-modulated (Fisher-z / RCIT) |
|---|---|---|
| naive PC | 0.88 / 0.88 | 0.88 / 0.88 |
| naive PC + u node | 0.88 / 0.88 | 0.88 / 0.88 |
| **oracle PC on [H, x]** | **0.97 / 0.96** | **0.97 / 0.96** |
| oracle on [H + noise (r = 0.95), x] | 0.95 | 0.95 |
| oracle, best linear f(x) for H | 0.86 | 0.86 |
| pipeline, no u | 0.77 / 0.77 | 0.77 / 0.76 |
| pipeline, u = env | 0.77 / 0.77 | 0.77 / 0.76 |
| pipeline, u = env + u node | 0.77 / 0.77 | 0.77 / 0.76 |
| pipeline, u = batch (negative control) | 0.78 / 0.77 | 0.77 / 0.76 |

Paired with naive PC (same test): **ΔF1 between −0.10 and −0.13 for every variant**, wins in 7–15 % of the
46 datasets, losses in 72–78 % (the rest are ties). The oracle shows that there is something to win:
confounded pairs linked drop from 0.84 to 0.01. The pipeline leaves them at 0.65–0.77.

Why, in plain words:

* **The latents do not carry the hidden root.** Mean span R² is 0.13–0.16 with k = 1, and the **median is
  0.01**: in most datasets the latent has nothing to do with H, and the mean comes from a few datasets where it
  partly works. The pilot looked better (0.26–0.29) because its 4 graphs happened to be easy. The ceiling (the
  share of H that a supervised regression can recover from x) is about 0.60.
* **u = env does almost nothing.** Span R² 0.157 with u = env against 0.131 with the random u = batch and 0.134
  without u on variance-modulated data; 0.148 / 0.140 / 0.144 on mean-modulated data. The graphs are the same.
  So even in the regime that the identifiability theory requires (10 environments, strong variance modulation
  of the hidden root only), **the iVAE does not use u to find the confounder.** This is the main result of D.
* **The variability diagnostic partly sees the right u.** Median `lambda_min_snr_var` is 1.51 for u = env on
  variance-modulated data against 1.06 for the random u (≈ 1 means no modulation). Telling env from batch with it
  gives an AUC of 0.69 (92 dataset × u pairs). `lambda_min_snr_mean` does the same for mean modulation (1.54
  against 0.88). Within variance-modulated runs it correlates with latent quality (ρ = 0.43 with span R²). So it
  detects that a u modulates *something*, and that the modulation is weak. The pilot value of 2.5 was optimistic.
* **Even a perfect linear proxy would not help** (best linear f(x): 0.86 against 0.88 for naive). The
  over-conditioning problem of section 4 is still there.
* **The u node changes nothing on the x–x skeleton.** We checked the graphs: with u = env it gets an edge in
  57 % of the runs on mean-modulated data and 9–12 % on variance-modulated data (a linear or RCIT test on a
  segment index barely sees a variance shift); with the random u, in 0–2 %. Even when u is linked, the
  observed skeleton stays the same (Fisher-z scores identical with and without the node; RCIT ±0.01).

**Signals** (1 000 settings, 6 % wins). The edge ratio predicts ΔF1 (ρ = 0.80), the mechanical effect of
section 4c. Two pilot findings **did not hold up** on the full run: the held-out −ELBO no longer tracks latent
quality (ρ = −0.03 with span R², against −0.74 in the pilot), and `redundancy_max` reverses sign (ρ = −0.41,
against +0.69). A depth-2 tree for "beats naive" is below chance (balanced accuracy 0.40): with 6 % wins there
is nothing to learn. Lesson: an 8-dataset pilot is not enough to validate a signal.

**Caveats.** Linear mechanisms, one strength setting, 10 environments, 2 000 rows. Derived data are generated
by us and must never be pooled with the benchmarks.

**Windows bug found on the way.** Chris's ledger lock (`failure_modes.store._locked`) used `fcntl` only. On
Windows it did nothing, and 2 of the 480 ledger rows were lost to concurrent appends. It now uses `msvcrt`
on Windows, with a concurrency test, and the ledger was rebuilt from the run folders. The earlier corpora
were checked and are complete (648, 1 800 and 36 runs).

## 4g. Experiment C on G04 (CSuite large_backdoor): the first win, for the wrong reason

G04 has a single graph, with a single eligible root, so this is **one dataset** (k = 1) and 10 seeds × 2 k rules
× 2 α × 2 tests = 80 runs. Treat it as an anecdote, not as evidence.

| method (α = 0.01) | F1 Fisher-z | confounded pair linked | F1 RCIT | confounded pair linked |
|---|---|---|---|---|
| naive PC on x | 0.875 | yes | 0.857 | yes |
| oracle PC on [H, x] | 0.875 | **yes** | **1.000** | no |
| oracle, best linear f(x) for H | 0.800 | yes | | |
| pipeline, k = true | **0.960** | **no (all 10 seeds)** | 0.893 | in 9 of 10 seeds |
| pipeline, k by ELBO | 0.559 | half | 0.719 | |

* **The pipeline with the true k beats naive PC with Fisher-z in 10 of 10 seeds**, at both α (+0.085 F1). It is
  the first setting of the whole batch where it wins consistently. With RCIT it wins at α = 0.01 (+0.04, 9 of
  10 seeds) and loses at α = 0.05 (−0.04).
* **But it wins for the wrong reason.** With Fisher-z, even the true H does not remove the confounded link
  (oracle: still linked, F1 0.875). The latent does remove it. So ẑ is not acting as a copy of H: it is a
  function of x that happens to explain away the spurious edge under a linear test, while keeping every true
  edge (recall 1.0). We do not understand this case yet; it should not be read as "deconfounding works".
* k by ELBO (about 3 latents) loses heavily again (−0.29 to −0.32 with Fisher-z).

## 5. Surprising behaviours

1. **B01 has a common cause that is not in its reference DAG.** In all 10 SynTReN networks, some root genes
   come in blocks that are almost copies of each other (|Spearman| 0.96–0.97). In network 1, for example,
   x1 and x3 have no parent in the DAG but are correlated at 0.96. A complete DAG would make roots
   independent. Our hypothesis (not checked in the SynTReN code) is that the simulator drives these input
   genes with a shared condition. This is a natural hidden confounder, which is the situation the pipeline
   is meant for.
2. **That missing cause explains only a small part of PC's failure on B01.** We added one hidden common
   cause per block of dependent roots and scored PC against the best skeleton reachable on that corrected
   graph (its MAG). The F1 goes only from 0.34 to 0.39, and about 20 false edges per network remain. The
   main reason for the failure must be elsewhere. Non-linearity is ruled out, at least for RCIT, which does
   not help (section 3). The remaining candidates are near-deterministic relations (two principal
   components hold about 90 % of the variance), which make partial correlations unstable, and the small
   sample (500 rows for 20 genes).
3. **α barely moves F1.** A larger α trades precision for recall and leaves F1 the same, on all three
   datasets.
4. **The DAG-based orientation score is pessimistic.** On G01 it gives 0.41, while the CPDAG-based score
   gives 0.60. Part of the "errors" are edges that PC cannot orient on purpose.
5. **The choice of CI test matters more than anything else measured so far.** RCIT instead of Fisher-z adds
   about 0.2 F1 on G01. For a tool that picks the settings by itself, "linear or non-linear test?" is a
   decision to make from the data, next to u and k.

## 6. Open questions and next steps

1. B01: should we score it against the DAG (as published) or against a corrected target that includes the
   missing root causes? We propose to report both and to keep the DAG as the headline, flagged.
2. B01: near-determinism and the missing root cause explain less than half of PC's failure (section 4d).
   What else? Saturation of the SynTReN kinetics, or n = 500 being too small for 20 genes.
3. **Signals:** we have warnings ("the pipeline will lose"), not positive signals ("the pipeline will help").
   With a win rate of 15 % (6 % on the derived data), positive cases are rare. A setting where the pipeline
   wins more often is needed before signals for success can be learned. G01 with RCIT and an oracle k is the
   closest so far (24 % wins), and B01 with one hidden node and the oracle k (43 %, but a near-tie).
4. **Experiment D says the iVAE ignores u** even when the theory's conditions are built in. Before more
   benchmarks, it is worth checking why on the simplest possible case (one hidden root, linear children,
   strong variance modulation): training length, prior parametrisation, the size of the modulation relative to
   the observation noise. Without that, no choice of u can help the pipeline.
5. **G04 win** (section 4g): find out what the latent encodes there, since it is not H.
6. **Recoverability ceiling as a descriptor.** The fraction of H that x can explain (0.4–0.55 on G01, 0.95 on
   B01) separates the two failure mechanisms. It needs H, so it cannot be computed on real data. Can a
   no-truth quantity stand in for it?
7. The pipeline with RCIT is slow when k is large: more latents means more nodes for PC, and RCIT costs
   ~40 s per run on average. A computer going to sleep also stretches runs and inflates the `pc_s` timings
   in the ledger (three runs show about 56 min).

## 7. Reproduce

The full runs of 25 Nov (about 11 h on 4 cores) use the same commands as below, with these changes:

* data: full G01 masks (`prepare_benchmarks.py --ids G01 --mask-k 1 2 --max-sets 3`), the G04 mask
  (`--ids G04 --mask-k 1`), and derived data for all graphs
  (`make_derived_benchmarks.py --ids G01 --modulation variance mean`);
* grids: the 10-seed versions (`bench_mask{1,2}_s10.yaml` for B01, `bench_mask{1,2}_ci_s10.yaml` for G01 and
  G04), `bench_derived_k1.yaml` for experiment D, and `bench_full_ci.yaml` for P03 and B09;
* experiment D on all graphs: drop `--pattern`, and pass both derived folders to the baselines.

The commands below are the original, smaller runs.

```powershell
# from the repo root, in the .venv
$env:OMP_NUM_THREADS = "1"
python scripts/prepare_benchmarks.py --ids B01 G01 G04                      # download (~9 MB) + convert
python scripts/prepare_benchmarks.py --ids B01 --mask-k 1 2 --max-sets 3    # masked B01 datasets

# experiment A (~90 s), then RCIT (~25 min on 4 cores, mostly B01)
python scripts/run_benchmark_baselines.py --data data/processed/benchmarks/B01 `
    data/processed/benchmarks/G01 data/processed/benchmarks/G04 --out results/benchmarks_marcos/expA --fci
python scripts/run_benchmark_baselines.py --data data/processed/benchmarks/B01 `
    data/processed/benchmarks/G01 data/processed/benchmarks/G04 --out results/benchmarks_marcos/expA `
    --tests rcit --workers 4

# experiment C on B01 (~30 min on 4 cores)
python scripts/run_corpus_parallel.py --data data/processed/benchmarks/B01/mask1 `
    --grid configs/grids/bench_mask1.yaml --out results/benchmarks_marcos/expC --workers 4
python scripts/run_corpus_parallel.py --data data/processed/benchmarks/B01/mask2 `
    --grid configs/grids/bench_mask2.yaml --out results/benchmarks_marcos/expC --workers 4
python scripts/evaluate_synthetic.py --out results/benchmarks_marcos/expC --workers 4
python scripts/analyze_benchmark_masking.py --corpus results/benchmarks_marcos/expC

# experiment C on G01, Fisher-z + RCIT (~1 h on 4 cores, awake laptop)
python scripts/prepare_benchmarks.py --ids G01 --mask-k 1 2 --max-sets 1
python scripts/run_corpus_parallel.py --data data/processed/benchmarks/G01/mask1 `
    --grid configs/grids/bench_mask1_ci.yaml --out results/benchmarks_marcos/expC_G01 --workers 4
python scripts/run_corpus_parallel.py --data data/processed/benchmarks/G01/mask2 `
    --grid configs/grids/bench_mask2_ci.yaml --out results/benchmarks_marcos/expC_G01 --workers 4
python scripts/evaluate_synthetic.py --out results/benchmarks_marcos/expC_G01 --workers 4
python scripts/run_benchmark_baselines.py --data data/processed/benchmarks/G01/mask1 `
    data/processed/benchmarks/G01/mask2 --tests fisherz rcit --alphas 0.01 0.05 --workers 4 `
    --out results/benchmarks_marcos/expC_G01/baselines_by_test
python scripts/analyze_benchmark_masking.py --corpus results/benchmarks_marcos/expC_G01 `
    --test-baselines results/benchmarks_marcos/expC_G01/baselines_by_test/runs.csv

# stress tests (section 4e): P03 and B09 (~15 min for the baselines, mostly RCIT; ~5 min for the pipeline)
python scripts/prepare_benchmarks.py --ids B09 P03
python scripts/run_benchmark_baselines.py --data data/processed/benchmarks/B09 data/processed/benchmarks/P03 `
    --out results/benchmarks_marcos/expA --fci --workers 3
python scripts/run_benchmark_baselines.py --data data/processed/benchmarks/B09 data/processed/benchmarks/P03 `
    --out results/benchmarks_marcos/expA --tests rcit --workers 3
python scripts/run_corpus_parallel.py --data data/processed/benchmarks/B09 --grid configs/grids/bench_full.yaml `
    --out results/benchmarks_marcos/expS --workers 1
python scripts/run_corpus_parallel.py --data data/processed/benchmarks/P03 --grid configs/grids/bench_full.yaml `
    --out results/benchmarks_marcos/expS --workers 2
python scripts/evaluate_synthetic.py --out results/benchmarks_marcos/expS --workers 3
python scripts/analyze_benchmark_stress.py --corpus results/benchmarks_marcos/expS `
    --hidden-cause P03:pressure_upwind,pressure_downwind,pressure_ambient,pressure_intake `
    --proxy P03:pressure_ambient --proxy P03:timestamp

# experiment D pilot (section 4f; ~20 min on 4 cores): derived data, grid, evaluation, baselines with u node
python scripts/make_derived_benchmarks.py --ids G01 --modulation variance mean --max-graphs 6
foreach ($m in "variance", "mean") { python scripts/run_corpus_parallel.py `
    --data data/derived/benchmarks/G01_D/$m --pattern "G01__g0[1-4]__*.csv" `
    --grid configs/grids/bench_derived.yaml --out results/benchmarks_marcos/expD --workers 4 }
python scripts/evaluate_synthetic.py --out results/benchmarks_marcos/expD --workers 4
python scripts/run_benchmark_baselines.py --data <the 8 pilot CSVs> --tests fisherz rcit --alphas 0.01 `
    --context env --workers 4 --out results/benchmarks_marcos/expD/baselines_by_test
python scripts/analyze_benchmark_masking.py --corpus results/benchmarks_marcos/expD `
    --test-baselines results/benchmarks_marcos/expD/baselines_by_test/runs.csv --k-label value --by modulation
python scripts/benchmark_signals.py --corpus results/benchmarks_marcos/expD `
    --test-baselines results/benchmarks_marcos/expD/baselines_by_test/runs.csv --out results/benchmarks_marcos/signals_expD

# no-truth signals (section 4c, ~5 min)
python scripts/benchmark_signals.py --corpus results/benchmarks_marcos/expC `
    --corpus results/benchmarks_marcos/expC_G01 `
    --test-baselines results/benchmarks_marcos/expC_G01/baselines_by_test/runs.csv `
    --out results/benchmarks_marcos/signals

pytest -q tests/test_benchmarks.py
```

* Raw archives: `data/raw/benchmarks/<ID>/`. Converted datasets: `data/processed/benchmarks/<ID>/` and
  `<ID>/mask<k>/`, with `meta/index.csv` holding the checks above. Results:
  `results/benchmarks_marcos/expA/{runs,summary}.csv` and `results/benchmarks_marcos/expC/evaluation/`
  (`analysis/` holds the tables of section 4). All these folders are git-ignored.
* Four analyses were one-off scripts and are not in the repo yet: the B01 missing root cause (section 5,
  point 2), the recoverability ceiling of section 4b (linear and random-forest R² of H from x), the
  gene-removal test of section 4d, and the P03 edge counts per latent of section 4e.
