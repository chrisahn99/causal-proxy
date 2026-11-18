# Failure modes of iVAE → PC on synthetic data with a known graph

*Branch `experiments/chris`, November 2026. Phase 1 of the kick-off deck ("validate the approach"): run the
graph-corpus pipeline (`docs/GRAPH_CORPUS.md`) on a wide range of synthetic regimes with a ground-truth DAG,
measure how close the graphs are to the truth, and find out **why** they fail.*

Figures and tables are in [`synthetic_microbiome/docs/failure_modes/`](failure_modes/). A PDF version that starts from the coarse
conclusions is in [`synthetic_microbiome/docs/report/failure_modes_report.pdf`](report/failure_modes_report.pdf). Commands to
reproduce everything are at the end of this page.

---

## TL;DR

1. **On average the pipeline does not beat naive PC.** Over 6 120 graphs on 102 OFAT datasets
   (34 regimes × 3 DAGs), PC on `[X, ẑ]` reaches skeleton F1 ≈ 0.27–0.31, the same as PC on `X` alone
   (0.28–0.30). PC on `[X, H_true]` (the oracle) reaches 0.66–0.70. This holds for every choice of `u`, every
   latent-dimension rule and every α. The pipeline wins against naive PC in only ~45 % of the
   (dataset, configuration) pairs.
2. **Two failure modes cancel each other out.**
   * **(A) Residual confounding: ẑ is a proxy that is not good enough.** The latents do remove
     confounding (confounded pairs left linked fall from 0.55 to ≈ 0.30), but no further. PC on
     `[X, H + independent noise]` leaves exactly the same fraction when `corr(H+noise, H) ≈ 0.99`, which is
     the quality the iVAE actually reaches. A dedicated experiment shows that removing the confounding needs
     a proxy correlation of **≥ 0.999 at n = 3 000**, and **more as n or the confounding strength grows**.
     More samples make things *worse*: the CI tests become powerful enough to detect the 1 % of the
     confounder that ẑ misses.
   * **(B) Over-conditioning: ẑ is computed from X itself.** Recall drops from 0.66 (naive) to ≈ 0.43,
     whereas a noisy oracle of the same quality keeps 0.61. Conditioning on `ẑ = g(X, u)`, a
     function of all the taxa including the pair being tested, explains away true edges. This gets worse
     when there are more latents than hidden factors, and the ELBO rule picks too many
     (mean k = 4.9 when the truth is 1).
     **Cross-fitting the encoder does not fix it** (§4b, 248 DAGs): K = 5 cross-fitting gives recall 0.44 vs
     0.43 in-sample (F1 Δ +0.004, p = 0.76), and clean sample splitting gives no gain either. The best
     *linear* proxy E[H | x, u] is also a function of X, yet keeps recall at 0.58 and reaches F1 0.40 (naive
     0.33). So the recall loss comes from **what ẑ encodes**: variance of X that is not H. It is not
     over-fitting, and it is not "being a function of X" as such.
     **Fixes aimed at the latent content do not help either** (§4c): choosing k by parallel analysis,
     pruning single-taxon latents, or even using the true k moves F1 by ≤ 0.012. Three *random projections*
     of X give the same F1 as the iVAE (0.316 vs 0.317, p = 0.74). Leave-pair-out proxies restore recall
     (0.96) but leave more confounded pairs linked than naive PC (0.81 vs 0.54). With proxies computed from
     X, every fix trades deconfounding against lost edges. A side finding: PC that *always* conditions on the
     true H reaches F1 0.98, against 0.70 when H enters PC as ordinary nodes.
3. **The choice of u (identifiability) barely reaches the graph.** With `u` = the true segments, MCC is
   0.90. With no `u` (a plain VAE), MCC is 0.78. Yet the *subspace* recovery (R² of H on all latents) is about the
   same (≈ 0.92–0.96), and the graph gains only +0.023 F1 (significant: Wilcoxon p = 0.02 over 248 paired DAGs;
   still at the naive level). Footprints gain more (+0.07 F1). PC conditions on the whole latent vector, so
   it only needs `span(ẑ) ≈ span(H)`, which a non-identifiable VAE already gives. **MCC is the wrong
   latent metric for this pipeline; subspace R² is the relevant one.**
4. **Some regimes break even the oracle.** These are non-linear mechanisms (parents or confounders),
   compositional counts, and confounders that reach most taxa (`hidden_children = 8` of 10). For non-linear
   *confounding*, a non-parametric CI test (RCIT) fixes it: the oracle goes from F1 0.17 to 0.62, and the iVAE
   pipeline then beats naive PC (0.37 vs 0.31, 8 DAGs), its clearest win. RCIT also restores the oracle for
   non-linear parent mechanisms (0.48 → 0.66). Compositional counts (closure + CLR) break everything whatever
   the test.
6. **Neither a stricter α nor a bigger iVAE fixes it.** Going from α = 1e-2 to 1e-12 trades confounded links
   (0.29 → 0.18) for recall (0.44 → 0.33): F1 stays at ≈ 0.31. Seven iVAE presets, up to a 4× larger network
   trained for 800 epochs, all give F1 0.28–0.32; the best latents by MCC / ELBO (learnt prior mean) do not give
   the best graph (§7b).
5. **Interactions make it worse, and nothing flags a bad graph.** Over 100 random regimes, the pipeline is
   *below* naive PC (F1 0.36 vs 0.44; it wins 30 % of the time). The deck's first hypothesis
   (strong u–z dependence ⇒ good graph) is not supported (ρ = −0.15 with F1). No recorded no-truth signal ranks
   the configurations of a dataset (|ρ| ≤ 0.1). A decision tree for "beats naive" is at chance level (AUC 0.52),
   and below chance out of domain.

---

## 1. Setup

### Synthetic corpus (`scripts/make_failure_corpus.py`)

The generator (`cei_ivae.data.make_toy_microbiome`) is the project's confounded-microbiome SCM:
`x_j = Σ_{i∈pa(j)} w_ij φ(x_i) + Σ_k λ_kj g(H_k) + ε_j`, with hidden factors `H | segment ~ N(μ_s, σ²_s)` and
segments = `age_group × diet`. Five arguments were added (plus `seq_depth`). With their defaults, the output is
byte-identical to the previous code (checked when the change was made; a unit test also covers the defaults):

| new argument | meaning |
|---|---|
| `hidden_strength` | multiplies the confounding loadings λ |
| `edge_weight_range` | range of the true effects \|w\| (default 0.5–1) |
| `hidden_mechanism` | `nonlinear`: H enters through `tanh(H) + 0.3 H²` (non-monotone) |
| `noise_dist` | `gaussian`, `laplace`, `student3` |
| `output` | `compositional`: multinomial read counts (5 000 reads, softmax of x), then CLR in the pipeline |

**OFAT family:** 34 regimes × 3 DAG seeds = 102 datasets. Each regime moves one factor away from a
baseline (n = 3 000, p = 10, 3 hidden factors × 5 children, degree 1, noise 0.3, 10 segments, informative u,
linear-Gaussian):

| factor | levels (baseline *) |
|---|---|
| n samples | 300, 1 000, 3 000*, 10 000 |
| n microbes p | 6, 10*, 20, 40 |
| noise std | 0.1, 0.3*, 0.8, 1.5 |
| expected degree | 0.5, 1*, 2, 3 |
| confounder strength | ×0.25, ×0.5, ×1*, ×2 |
| n hidden factors | 1, 2, 3*, 5 |
| children per hidden factor | 2, 3, 5*, 8 |
| informativeness of u (variance range of H across segments) | none (1, 1), weak (0.7, 1.4), medium (0.3, 3), base* (0.1, 5), strong (0.01, 20) |
| n segments | 2, 4, 10*, 20 |
| mechanism / hidden mechanism | linear*, non-linear |
| noise distribution | Gaussian*, Laplace, Student-t3 |
| output | continuous*, compositional |

**Random family:** 100 datasets whose factors are all drawn at random from wide ranges
(n 300–10 000, p 6–30, 1–5 hidden factors, …). These cover interactions between factors and give an
out-of-domain test set for the reliability signals.

### Pipeline grid

| grid | aux (u) | k | α | seeds | graphs / dataset |
|---|---|---|---|---|---|
| `failure_ofat.yaml` | none, all, top1:hetero, bottom1:hetero, col:age_group+diet (oracle u) | fixed:3, elbo:1-6 | 0.001, 0.01, 0.05 | 0, 1 | 60 |
| `failure_random.yaml` | none, all, top1:hetero, col:age_group+diet | elbo:1-6 | 0.01, 0.05 | 0, 1 | 16 |
| `failure_ksweep.yaml` (baseline + n_hidden datasets) | col:age_group+diet, top1:hetero | fixed:1,2,3,4,6 | 0.01 | 0, 1 | 20 |
| `failure_reps.yaml` (5 extra DAGs per OFAT regime, 170 datasets) | col:age_group+diet, none | fixed:3 | 0.01 | 0 | 2 |
| `failure_presets.yaml` (OFAT r0–r2) | col:age_group+diet | fixed:3 | 0.01 | 0 | 6 presets |

The iVAE preset is `base` except in the preset sweep. PC uses Fisher-z with tiers (ẑ ≺ X). Totals: 6 120 +
1 600 + 240 + 340 + 612 = **8 912 graphs, 0 failed runs**, on 372 datasets. The OFAT figures pool the 3 + 5 DAGs
of each level for the reference configurations. The datasets ran on 4 single-threaded workers (`scripts/run_failure_study.py`
splits the work by dataset so that each dataset's iVAE cache is kept).

### Evaluation (`cei_ivae.failure_modes.evaluate`, `scripts/evaluate_corpus.py`)

The graph pipeline never sees the truth. Evaluation is a separate step that compares the
**observed–observed subgraph** with the true microbe DAG:

* **skeleton** precision / recall / F1, SHD;
* **spurious edges**, split into *confounded* edges (the pair shares a hidden parent: what ẑ should remove)
  and *other* edges; `frac_confounded_pairs_linked` is the share of confounded pairs that end up linked;
* **orientation** of the recovered true edges: correct, reversed or undirected;
* **latents**: MCC with H (Hungarian matching), *subspace* R² of each H regressed on all latents, and the
  footprint of each matched latent (its observed neighbours) compared with the true children of H;
* **no-truth signals**: u–z dependence (η² and variance modulation of ẑ across the segments of the run's own
  u and of all candidates), seed stability (skeleton Jaccard between the two pipeline seeds),
  ELBO, active units, latent correlations, graph density, and the fraction of naive-PC edges removed;
* **baselines** per dataset and α: naive PC on X; oracle PC on `[X, H]`; **noisy oracles**
  PC on `[X, H + ε]` with `corr = 0.9, 0.95, 0.99`. A noisy oracle is a proxy as good as an iVAE with that
  quality, but *independent of X given H*. Comparing the iVAE with it separates mechanism (A) from mechanism (B).

---

## 2. The pipeline sits at the naive level, far from the oracle

![F1 by factor](failure_modes/ofat_f1.png)

Averaged over the linear regimes (α = 0.01):

| method | skeleton F1 | precision | recall | confounded pairs linked | other spurious | missed |
|---|---|---|---|---|---|---|
| naive PC on X | 0.30 | 0.21 | 0.66 | 0.55 | 0.77 | 1.6 |
| PC on [X, H + noise], corr 0.90 | 0.31 | 0.23 | 0.61 | 0.47 | 0.68 | 1.8 |
| PC on [X, H + noise], corr 0.95 | 0.34 | 0.25 | 0.61 | 0.42 | 0.62 | 1.8 |
| PC on [X, H + noise], corr 0.99 | 0.43 | 0.36 | 0.62 | 0.28 | 0.39 | 1.7 |
| **iVAE, oracle u, k = 3** | 0.30 | 0.25 | 0.43 | 0.29 | 0.56 | 2.5 |
| iVAE, u = top1:hetero, k = 3 | 0.29 | 0.24 | 0.42 | 0.30 | 0.55 | 2.5 |
| VAE, no u, k = 3 | 0.29 | 0.24 | 0.43 | 0.31 | 0.45 | 2.6 |
| iVAE, oracle u, k by ELBO | 0.27 | 0.24 | 0.38 | 0.27 | 0.52 | 2.7 |
| oracle PC on [X, H] | **0.70** | **0.77** | 0.69 | **0.04** | 0.22 | 1.5 |

* Precision stays low (≈ 0.25 against 0.77 for the oracle). Most reported edges are wrong in every
  linear regime except "few, weak or narrow confounders" (`n_hidden = 1`, `hidden_children = 2`). There,
  naive PC is already decent, and the iVAE does **worse** than naive (F1 0.49 vs 0.70 with one hidden
  factor and k = 3).
* The latents prune edges almost indiscriminately: relative to naive PC, they remove 46 % of the
  confounded links but also 35 % of the true edges.
* **Orientation is the one place where the latents help.** Of the true edges that are recovered, the
  share correctly oriented is 0.36 for naive PC, 0.44–0.48 with ẑ, 0.51–0.58 for the noisy oracles and 0.73
  for the oracle (k = 3, α = 0.01, linear regimes). The latents create `ẑ → x ← x'` v-structures that orient edges. Their footprints (the
  observed neighbours of each latent matched to an H) have F1 0.60–0.66 against the true children of that H
  (0.66 with the oracle u, 0.60 with a plain VAE). Here identifiability helps a little.
* Per-level F1 is noisy (3 DAGs per level, and the baseline DAGs have only 3–6 true edges). The
  aggregate statements above are robust. Single cells of the figure are not.

## 3. Failure mode A: the proxy is never good enough, and it gets worse with n

![Required proxy quality](failure_modes/proxy_quality_curve.png)

`scripts/proxy_quality_curve.py` removes the iVAE entirely. It runs PC on `[X, H + noise]` for 10 baseline
DAGs, n ∈ {300 … 30 000}, proxy correlation r ∈ {0.8 … 1} and three confounding strengths.

* At n = 3 000 and baseline strength, the share of confounded pairs left linked is 0.46 at r = 0.95,
  0.30 at r = 0.99, 0.09 at r = 0.999 and 0.05 with the true H.
* The required r **increases with n**. At n = 30 000, even r = 0.999 leaves 14 % (strength ×1) to 27 %
  (×2) of the confounded pairs linked. At n = 300 the curve is much flatter (0.23 at r = 0.95 against 0.46
  at n = 3 000), because the tests have little power. The price is that the oracle itself is weak there
  (F1 ≈ 0.5).
* Stronger confounding needs a better proxy. With loadings ×2, r = 0.999 still leaves 16 % at n = 3 000.

The iVAE latents span H with R² ≈ 0.93–0.98 (r ≈ 0.96–0.99). This is excellent by representation-learning
standards, but one to two orders of magnitude short of what a Fisher-z test with thousands of samples
needs. The matched comparison confirms it:

![Proxy noise vs iVAE](failure_modes/proxy_noise.png)

Left: at equal proxy quality, the iVAE leaves the same fraction of confounded pairs linked as the noisy
oracle (≈ 0.30 at r ≈ 0.99). **Mechanism A fully explains the residual spurious edges.** Right: recall is
much lower for the iVAE than for the noisy oracle at any quality, which is mechanism B.

**Consequence.** The `n_samples` factor shows the paradox: naive PC gets *more* confounded links with more
data (0.34 → 0.56 from n = 300 to 3 000, 8 DAGs), and so does the pipeline (0.13 → 0.30). Over all 7 720 graphs,
n/p is *negatively* correlated with F1 (Spearman −0.21).

## 4. Failure mode B: over-conditioning on a function of X

`ẑ = E[z | x, u]` uses every taxon. When PC tests `x_a ⫫ x_b | ẑ, S`, part of the dependence between
x_a and x_b is already "inside" ẑ, so true edges disappear. The noisy oracle, whose noise is independent of X,
does not lose them (recall 0.61–0.62 against 0.42–0.43 for the latents, at the same proxy quality).

The k-sweep shows that the effect grows with the number of latents:

![k sweep](failure_modes/ksweep.png)

* With 1 true hidden factor, k = 1 gives F1 0.72 (recall 0.76), better than naive (0.70). k = 3 drops to
  0.49 (recall 0.43), and k = 6 to 0.43 (recall 0.38). Extra latents do not stay empty. Each one is a
  further nonlinear summary of X that explains away true edges.
* Under-specifying k (k = 1 when there are 3 or 5 hidden factors) leaves confounding: subspace R² is
  0.35 / 0.20, and 0.48 / 0.33 of the confounded pairs stay linked.
* The `elbo:1-6` rule **over-selects**: the mean chosen k is 4.9 / 5.0 / 4.4 / 5.3 for 1 / 2 / 3 / 5 true
  factors. Every resolved-k strategy lost recall relative to `fixed:3` (0.38 vs 0.43). The ELBO keeps
  improving with more latents because the decoder uses them to model X, not H.

## 4b. Cross-fitted encoders do not fix over-conditioning (`scripts/crossfit_encoders.py`)

If (B) were caused by the encoder over-fitting the very samples PC tests, cross-fitting would remove it: the
ẑ of a sample would come from an encoder trained without that sample. We tested this on the 248 linear-mechanism
OFAT datasets (31 regimes × 8 DAGs). Settings: oracle u, k = 3, preset `base`, Fisher-z, α = 0.01.

* **Stitched cross-fitting on all n rows** (`ivae_cf2`, `ivae_cf5`): rows of fold f are encoded by the iVAE
  trained on the other folds. Each fold model is mapped to common coordinates by an affine map.
* **Sample splitting** (`ivae_split`): the iVAE is trained on half A and PC runs on half B only. It is compared
  with an iVAE trained on all rows, also running PC on half B (`ivae_in_half`).
* **Control `lin_*`**: the best *linear* function of (x, u) for H, an OLS fit of H on [1, X, U] that uses the
  truth. It is a function of X, like ẑ, but it targets H only.

![cross-fitting](failure_modes/crossfit.png)

| method (all n rows) | recall | confounded linked | F1 | subspace R² |
|---|---|---|---|---|
| naive | 0.65 | 0.54 | 0.33 | – |
| iVAE in-sample (pipeline) | 0.43 | 0.29 | 0.32 | 0.93 |
| iVAE cross-fit K = 2 | 0.40 | 0.30 | 0.30 | 0.92 |
| iVAE cross-fit K = 5 | 0.44 | 0.29 | 0.32 | 0.92 |
| linear E[H\|x,u], in-sample | 0.58 | 0.31 | 0.40 | 0.97 |
| linear E[H\|x,u], cross-fit | 0.58 | 0.31 | 0.40 | 0.97 |
| noisy oracle r = 0.99 | 0.62 | 0.29 | 0.45 | 0.98 |
| oracle H | 0.68 | 0.05 | 0.70 | 1 |

* **Cross-fitting changes nothing.** K = 5 vs in-sample: F1 +0.004 (Wilcoxon p = 0.76), recall +0.009
  (p = 0.88). Sample splitting vs in-sample on the same half: F1 −0.007 (p = 0.35). K = 2 stitching is
  slightly *worse* (F1 −0.020, p = 0.005), because the two half-data encoders differ by more than an affine map.
  The linear proxy is just as insensitive (cross-fit vs in-sample Δ F1 −0.001). Encoder over-fitting is not the
  mechanism.
* **Being a function of X costs little by itself.** The linear proxy loses 0.04 recall against a noisy oracle
  of similar quality (0.58 vs 0.62). It removes as many confounded links as the iVAE (0.31 vs 0.29) and beats
  naive PC clearly (F1 0.40 vs 0.33, p < 1e-17).
* **The iVAE loses 0.15 more recall than the linear proxy, because its latents carry variance that is not H.**
  We regress each saved latent on H. Its R² ("how much of ẑ is H") predicts the recall loss
  (Spearman ρ = −0.30 against the linear proxy, −0.39 against naive, p < 1e-5). The regimes with the worst
  loss are those where ẑ is least H-like:

  | regime | R²(ẑ ~ H) | recall lost vs linear proxy |
  |---|---|---|
  | `n_hidden = 1` (k = 3 > K) | 0.33 | 0.54 |
  | `noise_std = 1.5` | 0.61 | 0.54 |
  | `hidden_strength = 0.25` | 0.72 | 0.40 |
  | `n_hidden = 2` | 0.66 | 0.33 |
  | baseline | 0.98 | −0.04 |

  When the confounder is weak relative to the microbe noise, or k exceeds the number of hidden factors, the iVAE
  spends latents on taxon-specific variation. Conditioning on such a latent is close to conditioning on a taxon
  itself, which explains away its true edges. The ELBO rewards exactly this.
* **Consequences.**
  * The fix for (B) is to make ẑ contain *only* confounder variance. Candidates:
    * choose k for the graph rather than the ELBO;
    * penalise latents that are dominated by a single taxon (decoder Jacobian sparsity, or a minimum number of
      children per latent);
    * leave-pair-out encoders (ẑ for testing (x_a, x_b) computed without x_a, x_b). Unlike cross-fitting
      over samples, this removes exactly the leakage that matters.
  * "Over-conditioning" should not be described as a sample-reuse effect.
  * These candidate fixes are tested in §4c. None of them improves the graph.

## 4c. Fixes for over-conditioning: none escapes the trade-off (`scripts/fix_overconditioning.py`)

§4b pointed at latents that carry taxon-specific variance. We tested fixes that change what goes into ẑ, and
fixes that change how PC uses it. The data are the same 248 linear-mechanism DAGs: oracle u, preset `base`,
Fisher-z, α = 0.01.

![fixes](failure_modes/fix_overcond.png)

**(1) Choosing the latents better: within ±0.012 F1 of the pipeline.**

| pipeline PC, latents as nodes | recall | confounded linked | F1 | Δ F1 vs pipeline (p) |
|---|---|---|---|---|
| naive PC (= 3 pure-noise latents) | 0.65 | 0.54 | 0.33 | |
| 3 random projections of X | 0.50 | 0.38 | 0.32 | −0.000 (0.74) |
| **pipeline (k = 3)** | 0.43 | 0.29 | 0.32 | |
| k by parallel analysis | 0.45 | 0.30 | 0.32 | +0.005 (0.82) |
| k = 3, single-taxon latents dropped | 0.46 | 0.31 | 0.33 | +0.012 (0.16) |
| k = 5, single-taxon latents dropped | 0.42 | 0.30 | 0.31 | −0.011 (0.08) |
| k = true number of H (ceiling) | 0.44 | 0.30 | 0.32 | +0.007 (0.10) |
| linear E[H \| x, u] (uses the truth) | 0.58 | 0.31 | 0.40 | |
| oracle H | 0.68 | 0.05 | 0.70 | |

* **The right k helps only when the pipeline's k = 3 is too many.** With 1 hidden factor, F1 goes from 0.36 to
  0.52 with the true k (0.51 with pruning). With 2 factors it goes from 0.29 to 0.40 (0.41 with parallel
  analysis). Elsewhere it changes nothing. Parallel analysis finds the true k in 158 / 248 DAGs and
  under-selects the rest (55 of 224 three-factor DAGs get k = 2).
* **Pruning finds the junk:** at k = 5, the dropped latents have R² 0.20 on H. Pruning still gives no F1
  gain. It adds +0.03 recall (p = 5e-5) at the price of +0.02 confounded links.
* **A random 3-dimensional linear summary of X gives the same F1 as the iVAE pipeline** (0.316 vs 0.317,
  paired p = 0.74, wins 49 %). The iVAE removes 0.09 more confounded links and loses 0.06 more recall. Pure-noise
  latents give exactly naive PC, so the effect is not "more tests". It comes from conditioning on summaries of X.

**(2) Changing how PC uses the proxy.** We implemented a stable-PC skeleton with Fisher-z that **always**
conditions on a latent block C. The block may depend on the tested pair (a, b), which is what makes
leave-pair-out possible. On naive PC it reproduces causal-learn exactly.

| skeleton PC, always conditioning on C | recall | confounded linked | F1 |
|---|---|---|---|
| C = ∅ (naive) | 0.65 | 0.54 | 0.33 |
| C = iVAE ẑ (k = 3) | 0.60 | 0.51 | 0.24 |
| C = linear E[H \| x, u] | 0.83 | 0.57 | 0.36 |
| C = ẑ predicted without x_a, x_b (linear leave-pair-out) | 0.96 | 0.81 | 0.30 |
| C = linear E[H \| x without a, b; u] | 0.97 | 0.82 | 0.31 |
| C = iVAE retrained without x_a, x_b (24 DAGs of 8 hard regimes; naive on these: 0.71 / 0.65 / 0.29) | 0.96 | 0.87 | 0.26 |
| C = H + independent noise, r = 0.99 | 0.97 | 0.53 | 0.49 |
| **C = H** | **0.99** | **0.00** | **0.98** |

* **With the true H, always conditioning gives an almost perfect skeleton (F1 0.98, against 0.70 in the
  pipeline's design).** The pipeline's "oracle ceiling" of 0.70 is therefore a property of putting H into PC
  as ordinary nodes, not of the data. In that design PC may test (and delete) an edge with sets that leave H
  out; we reproduced the gap with our own implementation, so it is not a causal-learn issue.
* **Proxies independent of X no longer over-condition** (recall 0.97 at r = 0.99), but they barely
  deconfound (0.53 of confounded pairs still linked). Mechanism A then rules alone: as in §3, a 0.99 proxy
  is far from enough.
* **Leave-pair-out removes the over-conditioning but undoes the deconfounding.** Without x_a and x_b, recall is
  back to 0.96–0.97. But 0.81–0.82 of the confounded pairs stay linked, *more* than naive PC (0.54). Two likely
  reasons:
  * x_a and x_b are themselves the best measurements of their shared confounder, so the proxy loses precision;
  * the proxy is then built from the other taxa, including descendants of a and b, and conditioning on a
    descendant of a and of H opens new paths between them.

  The truth-supervised linear version behaves the same, so this is not an iVAE problem.

![trade-off](failure_modes/fix_frontier.png)

**Bottom line.** Every proxy we computed from the observed taxa lies on one trade-off between deconfounding
and lost true edges. This covers iVAE latents with any k, pruned latents, random projections, the best linear
predictor, and leave-pair-out versions of each. Only the true H, or a proxy that is both near-perfect and
independent of X, gets out of it. Two directions remain open:
1. CI tests that tolerate a known amount of residual confounding, in the always-condition design (that design
   is what makes the oracle 0.98);
2. information on H that does not come from the tested taxa. Examples are other omics layers, or a proxy
   computed from u alone: E[H | u] is independent of the taxa noise, but probably weak.

## 5. Identifiability and the choice of u barely matter for this step

| aux strategy | MCC(ẑ, H) | subspace R² | skeleton F1 | recall | confounded linked |
|---|---|---|---|---|---|
| col:age_group+diet (oracle u) | 0.90 | 0.94 | 0.30 | 0.43 | 0.29 |
| all candidates | 0.91 | 0.94 | 0.31 | 0.44 | 0.30 |
| top1:hetero | 0.86 | 0.94 | 0.29 | 0.42 | 0.30 |
| bottom1:hetero (sex, uninformative) | 0.77 | 0.93 | 0.28 | 0.42 | 0.30 |
| none (plain VAE) | 0.77 | 0.93 | 0.29 | 0.43 | 0.31 |

(k = 3, α = 0.01, linear regimes.) The `aux_informativeness` and `n_segments` factors tell the same story.
Making u uninformative lowers MCC from 0.92 to 0.72, yet the pipeline's position relative to naive PC does not
change (ΔF1 vs naive: +0.04 at base, +0.11 with no information in u).

![MCC by factor](failure_modes/ofat_mcc.png) ![Subspace R² by factor](failure_modes/ofat_span_r2.png)

Paired over 248 DAGs (3 + 5 replicates, k = 3, linear regimes), the true u vs no u gives: MCC +0.12
(p < 1e-30), subspace R² +0.008, F1 +0.023 (p = 0.02), footprint F1 +0.07 (p < 1e-11). This is a real but small
gain, and the pipeline still sits at the naive level (ΔF1 vs naive −0.01 with u, −0.03 without).

**Why.** A PC conditioning set containing all latents is invariant to any invertible linear mixing of the
latents. Identifiability (recovering each H_k individually) matters for *interpreting* latents (slide 15,
"semantics of the latent factors") and for latent footprints, not for cleaning the observed graph.
**For Phase 2 this means the choice of u cannot be validated by graph quality**, and graph quality cannot
be improved by choosing u better.

## 6. The random design: interactions make it worse, and bad graphs are hard to detect

### 6a. Graph quality over 100 random regimes

Over 100 datasets with all factors drawn at random (1 600 graphs), the pipeline is **below** naive PC:

| | skeleton F1 | ΔF1 vs naive | wins vs naive | subspace R² | MCC |
|---|---|---|---|---|---|
| naive PC (α = 0.01) | 0.44 | | | | |
| iVAE, oracle u, k by ELBO | 0.36 | −0.08 | 30 % | 0.64 | 0.67 |
| iVAE, u = top1:hetero | 0.36 | −0.08 | 26 % | 0.64 | 0.66 |
| VAE, no u | 0.35 | −0.09 | 34 % | 0.64 | 0.63 |
| PC on [X, H + noise], corr 0.99 | 0.51 | | | | |
| oracle PC on [X, H] | 0.53 | | | | |

Even in the 34 linear, continuous datasets, ΔF1 = −0.05 (wins 32 %). Per dataset (Spearman, oracle u), the
gain over naive PC grows with **the number of taxa** (+0.40) and **the reach of each confounder**
(`hidden_children`, +0.33), i.e. when there is a lot of confounding to remove. It shrinks with **the density
of the true graph** (−0.34): more true edges give over-conditioning (mechanism B) more to destroy. The
informativeness of u (log variance ratio across segments) helps only marginally (+0.19), and the number of
segments not at all (+0.02).

### 6b. Signals without ground truth

For every run, the evaluation records signals that are available on real data. Spearman correlation with
graph quality, over all 7 720 OFAT + random graphs (`signals_vs_*.csv`):

| signal | vs skeleton F1 | vs ΔF1 (vs naive) | within a dataset (vs F1) |
|---|---|---|---|
| held-out −ELBO / p | +0.24 | −0.07 | +0.04 |
| n / p | −0.21 | −0.10 | n/a |
| seed stability (skeleton Jaccard) | +0.16 | +0.07 | +0.04 |
| graph density (edges / p) | −0.16 | +0.15 | +0.04 |
| **u–z dependence**, variance modulation (all candidates) | −0.15 | +0.15 | +0.06 |
| **u–z dependence**, η² (all candidates) | −0.08 | +0.15 | +0.02 |
| u–z dependence, own u | −0.05 / −0.01 | +0.11 / +0.08 | +0.04 |
| fraction of naive edges removed | −0.11 | −0.11 | −0.06 |
| k resolved | +0.01 | −0.10 | −0.10 |

* **The deck's first hypothesis is not supported.** A strong u–z dependence goes with a slightly *lower*
  absolute F1, and only weakly with a gain over naive PC (+0.15). Within a dataset it does not rank
  configurations at all (|ρ| ≤ 0.06). This follows from section 5: u shapes *which basis* of the latent
  subspace is learned, which PC does not care about.
* No signal ranks configurations of the **same** dataset (all within-dataset |ρ| ≤ 0.1). The signals
  mostly detect the *regime* (n/p, correlation structure), not whether a given configuration worked.
* Decision trees (depth 3, `class_weight = balanced`, 5-fold CV grouped by dataset):

  | target | positives | CV AUC | train on OFAT → test on random |
  |---|---|---|---|
  | skeleton F1 ≥ 0.7 | 2.8 % | 0.71 (top split: mean \|corr(X)\|) | 0.41 |
  | beats naive PC | 39 % | 0.52 | 0.45 |

  The only learnable target is "this dataset is easy" (low mean |corr(X)| ⇒ weak confounding). The tree
  does not transfer across domains (AUC < 0.5 out of domain), which is the deck's own warning on slide 18.
  **None of the recorded signals can tell a reliable graph from a risky one.** Signals that target the two
  failure mechanisms directly are needed. Suggestions:
  * for mechanism A, residual dependence after conditioning on ẑ, e.g. partial correlations between taxa
    that a latent loads on together. These should vanish if ẑ is a sufficient proxy;
  * for mechanism B, the edges lost relative to a cross-fitted ẑ.

![signals vs F1](failure_modes/signals_scatter_random.png)

## 7. Regimes where even the oracle fails

| regime | oracle F1 (Fisher-z) | comment |
|---|---|---|
| non-linear confounding (`hidden_mechanism = nonlinear`) | 0.12 | H enters through tanh(H) + 0.3H². Conditioning on H *linearly* cannot block it. MCC with H drops to 0.52. |
| compositional counts + CLR | 0.27 | closure creates dependence between all taxa. The CLR correlation matrix is singular. |
| non-linear parent mechanisms | 0.43 | tanh parent effects are partly invisible to partial correlation |
| confounders reaching 8 of 10 taxa | 0.19 | almost every pair is confounded and the true edges drown |
| 5 hidden factors | 0.47 | |

**Is it the CI test?** `scripts/nonparametric_ci_check.py` re-runs PC with RCIT (non-parametric, on a
subsample of 2 000) on the 8 DAGs (3 OFAT + 5 replicates) of four regimes, using the saved latents
(`nonparametric_ci_table.csv`). Values are skeleton F1:

| regime | test | naive | iVAE ẑ (oracle u, k = 3) | oracle [X, H] |
|---|---|---|---|---|
| baseline (linear) | Fisher-z | 0.16 | 0.24 | 0.64 |
| | RCIT | 0.17 | 0.20 | 0.54 |
| non-linear confounding | Fisher-z | 0.17 | 0.15 | 0.17 |
| | **RCIT** | 0.31 | **0.37** | **0.62** |
| non-linear parents | Fisher-z | 0.17 | 0.21 | 0.48 |
| | RCIT | 0.28 | 0.30 | 0.66 |
| compositional | Fisher-z | 0.19 | 0.22 | 0.21 |
| | RCIT | 0.21 | 0.19 | 0.23 |

![RCIT](failure_modes/rcit.png)

* **Non-linear confounding is a test problem.** With RCIT the oracle is back to 0.62, and the iVAE latents
  (which can represent g(H)) beat naive PC (0.37 vs 0.31). This is the clearest regime where the iVAE step pays
  off, *provided* the CI test is non-parametric.
* **Non-linear parent mechanisms are also rescued by RCIT for the oracle** (0.48 → 0.66). The latents then only
  match naive PC (0.30 vs 0.28). *(The earlier 3-DAG check suggested otherwise; with 8 DAGs it does not hold.)*
* **Compositional data is not a CI-test problem.** Closure and CLR break the oracle too. A microbiome
  pipeline needs a compositional-aware model (a count / ZINB decoder, or ALR with a reference taxon) before the
  graph step means anything.
* On the linear baseline, RCIT lowers the confounded links of the latents (0.29 → 0.20) only because it is
  weaker (subsample, lower power). Recall falls too. This is the flip side of mechanism A.

## 7b. Neither a stricter α nor a different iVAE fixes it

**α sweep** (`scripts/alpha_sweep.py`): PC re-run on the saved latents of the 8 DAGs of every linear regime,
α ∈ {1e-2 … 1e-12}:

| | α = 1e-2 | 1e-4 | 1e-8 | 1e-12 |
|---|---|---|---|---|
| iVAE latents: F1 / recall / confounded linked | 0.33 / 0.44 / 0.29 | 0.32 / 0.40 / 0.24 | 0.31 / 0.35 / 0.20 | 0.31 / 0.33 / 0.18 |
| naive PC: F1 | 0.34 | 0.34 | 0.33 | 0.33 |
| oracle: F1 | 0.70 | 0.66 | 0.59 | 0.54 |

![alpha sweep](failure_modes/alpha_sweep.png)

A stricter test moves along the same precision–recall trade-off. It cannot separate residual confounding
(weak, but detectable with large n) from true edges (also sometimes weak).

**iVAE presets** (`failure_presets.yaml`, true u, k = 3, 93 linear datasets × 7 presets):

| preset | MCC | subspace R² | held-out −ELBO | F1 | recall | confounded linked | footprint F1 |
|---|---|---|---|---|---|---|---|
| fixed decoder variance | 0.86 | 0.88 | 13.9 | 0.31 | 0.46 | 0.31 | 0.63 |
| β = 2 | 0.85 | 0.89 | 11.4 | 0.32 | 0.49 | 0.30 | 0.62 |
| base (64×3) | 0.90 | 0.94 | 7.0 | 0.31 | 0.45 | 0.30 | 0.66 |
| large (128×4) | 0.90 | 0.94 | 7.3 | 0.30 | 0.45 | 0.29 | 0.66 |
| XL-long (256×4, 800 epochs) | 0.90 | 0.94 | 6.9 | 0.31 | 0.46 | 0.29 | 0.67 |
| small (32×2) | 0.89 | 0.94 | 7.0 | 0.28 | 0.40 | 0.30 | 0.65 |
| learnt prior mean | **0.94** | **0.94** | **6.6** | 0.29 | 0.42 | 0.29 | **0.70** |

![presets](failure_modes/presets.png)

Every preset leaves ≈ 0.30 of the confounded pairs linked, and F1 stays at 0.28–0.32 (naive 0.30). The best latent
model (learnt prior mean: highest MCC, best ELBO, best footprints) does not give the best graph. **Better latents,
by any latent metric, do not translate into better graphs.**

## 8. What this means for the project

1. **The bottleneck is the CI-testing step, not latent recovery.** The iVAE already recovers the confounder
   subspace to R² ≈ 0.93–0.98. Pushing MCC higher will not close the gap with the oracle, because the
   required proxy quality grows with n. Promising directions, by expected impact:
   * **CI tests that account for proxy error**: test `x_a ⫫ x_b | ẑ` with a tolerance that scales with
     the estimated residual confounding, or treat ẑ as an error-in-variables regressor. This directly
     targets mechanism A.
   * **Fixes for mechanism B tested and rejected** (§4b, §4c): cross-fitting the encoder; choosing k by
     parallel analysis or the true k; pruning single-taxon latents; leave-pair-out proxies. Each one only
     moves along the deconfounding / lost-edge trade-off.
   * **Always condition on the latents** instead of treating them as optional PC nodes. With the true H this
     gives F1 0.98 instead of 0.70. With imperfect proxies it needs a CI test that tolerates the residual
     confounding (mechanism A), which is the open problem.
   * **A non-parametric CI test** (RCIT) when confounding or mechanisms may be non-linear (§7). In the corpus
     this is the only setting where the iVAE step clearly beats naive PC.
   * **A compositional-aware front end** (count decoder, ALR) before trusting any graph on 16S data.
   * **Choose k for the graph, not for the ELBO**, e.g. the smallest k beyond which naive-edge removal
     saturates, or k from a held-out CI-calibration criterion.
2. **Report subspace R², not only MCC**, when validating latents for causal discovery.
3. **Benchmarks with exact DAGs (SynTReN, SERGIO, GraN-DAG) should be read with the n effect in mind.** Large n
   makes the pipeline look worse. Phase 1 results should be stratified by n and by confounding strength.
4. **For the decision tree (slides 12–13):** the candidate signals of the deck (u–z dependence, seed
   stability, ELBO, n/p) do not separate good from bad graphs on synthetic data where the answer is known.
   Before applying the tree to Lusis data, new signals aimed at mechanisms A and B are needed (§6b). The
   tree must also be validated across generators, since it failed to transfer from OFAT to random here.
5. **Where the iVAE step is worth it** (random design, §6a): many taxa, confounders that touch many taxa,
   and a sparse true graph. Microbiome data plausibly has the first two. The third is unknown.

## 9. Caveats

* Only the `base` iVAE preset and PC were tested. The full grids use Fisher-z. RCIT was only spot-checked
  (§7, 3 DAGs per regime). The conclusions on mechanism A concern powerful CI tests: a weaker test hides
  residual confounding but also loses true edges.
* 3 DAGs per OFAT level. Per-level differences smaller than ≈ 0.1 F1 are within noise. The baseline DAGs
  are sparse (3–6 true edges for 10 taxa), which makes F1 jumpy.
* The same seed gives the same DAG only for factors that do not change the random draws made before the
  DAG (noise, strength, u informativeness, segments, mechanisms, output). For n, p, number / reach of
  hidden factors and density, each level draws a new graph.
* For `hidden_mechanism = nonlinear`, the "oracle" conditions on H, not on the true confounding signal g(H).
  Its failure shows the limit of Fisher-z, not of the oracle idea.

## 10. Reproduce

```bash
# environment: micromamba / conda env from environment.yml, then
python synthetic_microbiome/scripts/make_failure_corpus.py --out synthetic_microbiome/data/failure_corpus --replicates 3 --n-random 100
python synthetic_microbiome/scripts/run_failure_study.py --data synthetic_microbiome/data/failure_corpus --pattern 'ofat__*.csv' \
    --grid synthetic_microbiome/configs/failure_ofat.yaml --out synthetic_microbiome/results/failure_ofat --workers 4
python synthetic_microbiome/scripts/run_failure_study.py --data synthetic_microbiome/data/failure_corpus --pattern 'rand__*.csv' \
    --grid synthetic_microbiome/configs/failure_random.yaml --out synthetic_microbiome/results/failure_random --workers 4
python synthetic_microbiome/scripts/run_failure_study.py --data synthetic_microbiome/data/failure_corpus --pattern 'ofat__[bn]*_[bh]*.csv' \
    --grid synthetic_microbiome/configs/failure_ksweep.yaml --out synthetic_microbiome/results/failure_ksweep --workers 2
for c in failure_ofat failure_random failure_ksweep; do python synthetic_microbiome/scripts/evaluate_corpus.py --out results/$c --workers 2; done
python synthetic_microbiome/scripts/proxy_quality_curve.py --hidden-strength 0.5 1.0 2.0 --out synthetic_microbiome/docs/failure_modes/proxy_quality_curve.csv
python synthetic_microbiome/scripts/make_failure_corpus.py --out synthetic_microbiome/data/failure_corpus --replicates 5 --replicate-start 3 --n-random 0 --append-design
python synthetic_microbiome/scripts/run_failure_study.py --data synthetic_microbiome/data/failure_corpus --pattern 'ofat__*__r[3-7].csv' \
    --grid synthetic_microbiome/configs/failure_reps.yaml --out synthetic_microbiome/results/failure_reps --workers 4
python synthetic_microbiome/scripts/run_failure_study.py --data synthetic_microbiome/data/failure_corpus --pattern 'ofat__*__r[0-2].csv' \
    --grid synthetic_microbiome/configs/failure_presets.yaml --out synthetic_microbiome/results/failure_presets --workers 4
for c in failure_reps failure_presets; do python synthetic_microbiome/scripts/evaluate_corpus.py --out results/$c --workers 2; done
python synthetic_microbiome/scripts/nonparametric_ci_check.py --corpus synthetic_microbiome/results/failure_ofat synthetic_microbiome/results/failure_reps --workers 2
python synthetic_microbiome/scripts/alpha_sweep.py --corpus synthetic_microbiome/results/failure_ofat synthetic_microbiome/results/failure_reps --workers 2
python synthetic_microbiome/scripts/crossfit_encoders.py --corpus synthetic_microbiome/results/failure_ofat synthetic_microbiome/results/failure_reps --workers 5
python synthetic_microbiome/scripts/analyze_crossfit.py && python synthetic_microbiome/scripts/latent_excess.py --corpus synthetic_microbiome/results/failure_ofat synthetic_microbiome/results/failure_reps
python synthetic_microbiome/scripts/fix_overconditioning.py --corpus synthetic_microbiome/results/failure_ofat synthetic_microbiome/results/failure_reps --workers 4
python synthetic_microbiome/scripts/fix_overconditioning.py --corpus synthetic_microbiome/results/failure_ofat synthetic_microbiome/results/failure_reps --no-part1 \
    --out synthetic_microbiome/docs/failure_modes/fix_skeleton.csv --workers 4
python synthetic_microbiome/scripts/fix_overconditioning.py --corpus synthetic_microbiome/results/failure_ofat --no-part1 --lpo --workers 2 \
    --only "(baseline__base|n_hidden__1|n_hidden__2|noise_std__0.8|noise_std__1.5|hidden_strength__0.25|hidden_strength__0.5|hidden_children__3)__r[0-2]" \
    --out synthetic_microbiome/docs/failure_modes/fix_lpo.csv
python synthetic_microbiome/scripts/proxy_controls.py --corpus synthetic_microbiome/results/failure_ofat synthetic_microbiome/results/failure_reps --workers 3
python synthetic_microbiome/scripts/analyze_fixes.py
python synthetic_microbiome/scripts/analyze_failure_study.py --ofat synthetic_microbiome/results/failure_ofat --random synthetic_microbiome/results/failure_random \
    --ksweep synthetic_microbiome/results/failure_ksweep --reps synthetic_microbiome/results/failure_reps --presets synthetic_microbiome/results/failure_presets \
    --design synthetic_microbiome/data/failure_corpus/design.csv --figs synthetic_microbiome/docs/failure_modes
python synthetic_microbiome/scripts/make_report_tables.py && (cd synthetic_microbiome/docs/report && latexmk -pdf failure_modes_report.tex)
```

Compute: about 2 h on 4 single-threaded workers (laptop, 10 cores) for the OFAT (1 h 20) and random (35 min)
corpora. Evaluation takes ≈ 5 min with 2 workers.
