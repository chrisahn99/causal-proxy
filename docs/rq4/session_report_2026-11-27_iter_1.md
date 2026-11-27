# Session report 2026-11-27, iteration 1: RQ4, diagnostics without ground truth

Branch `experiments/rq4`. Synthetic data only. One night session.
Tables: `docs/rq4/iter1/*.csv`. Figures: `docs/rq4/iter1/fig/`. Code and how to reproduce: end of the report.

> **RQ4.** Does the residual-confounding spectrum rank-correlate with the gain over naive PC?
> More broadly: which ground-truth-free signals predict when augmentation helps?

## TL;DR

1. **Augmentation with learned proxies rarely helps.** Here "the pipeline" means in-sample proxies plus `pc_always`. It beats naive PC in only 10–16% of (world, proxy) pairs, against 71% for a noisy oracle of the truth. The leave-pair-out (lpo) encoders bring the gain back to about 0 (+0.01 F1; positive in 44% of pairs). So RQ4 is mostly a question of **detecting the minority of cases where it works**, at a 13% base rate.
2. **The residual spectrum does rank-correlate with the gain across worlds**, but only moderately: `spec_drop` gives ρ = 0.42 [0.33, 0.50] and AUROC 0.80 [0.73, 0.84]. Most of that signal is **how confounded the world is**, which naive data alone already shows: `spec_excess_naive` gives AUROC 0.77. Added to world-only features, the spectrum adds +0.014 AUROC. **Within a world**, the spectrum does *not* rank learned proxies (ρ = 0.05). It ranks noisy oracles well (ρ = −0.52).
3. **The best signal is the encoder gap**: edges(lpo graph) − edges(in-sample graph). It gives ρ = 0.64 [0.59, 0.69] and AUROC 0.88 [0.85, 0.90]. It ranks proxies within a world (ρ = 0.49; positive in 84% of worlds). Its threshold transfers across families, u roles, d, N, pervasiveness and proxy kind (off-diagonal balanced accuracy 0.74–0.81). It also replicates on an out-of-distribution design: scale-free graphs, Laplace noise, unseen u roles C and E. There it gives ρ = 0.65 and AUROC 0.90 [0.82, 0.96]. A nearly free surrogate (the PCA encoder gap) still reaches AUROC 0.82.
4. **Mechanism behind (2) and (3).** Learned proxies mostly fail by **adding** spurious *non-confounded* edges (collider opening, M2), not by keeping confounded ones (M1). Signals of residual confounding (spectrum, edge growth) measure M1, so they are blind to the dominant failure. Leakage signals (encoder gap, edges added w.r.t. naive) see it. Contrast this with the noisy oracle, which has no M2: there the spectrum and edge growth work as the theory predicts.
5. **Representation-quality signals fail, as the research plan predicted.** Held-out ELBO, copy-latent score, factorization given u and seed stability all have AUROC 0.46–0.63. When used to *select* k or u, the ELBO, the residual spectrum and even the truth-based R²(H | ẑ) do **worse than random**. They all reward capturing more of X (large k), which is exactly what increases leakage.
6. **The spectrum is not calibrated in absolute terms (4.2).**
   - The Marchenko–Pastur and permutation nulls flag a "spike" in 100% of confounder-free sparse-DAG worlds.
   - The spike count (~5) does not depend on the number of uncaptured confounders.
   - A graph-aware parametric null is calibrated only with the *true* DAG: 4% false positives in linear worlds, about 60% power. With the *learned* graph it is either anti-conservative (orientation errors) or powerless, because PC turns residual confounding into edges that the null then absorbs.
   - In relative use (the same data, two proxies), it ranks correctly about 86–90% of the time.
7. **Combining signals (4.4) helps little over the encoder gap.** Under leave-one-family-out validation:

   | features | AUROC |
   |---|---|
   | world-only baseline | 0.75 |
   | spectrum | 0.73 |
   | encoder gap | 0.83 |
   | all signals | 0.82 |

   The combined regressor is better at ranking the *size* of the gain: Spearman 0.76–0.78, against 0.70 for the encoder gap. Calibration is acceptable; the top decile is slightly over-confident.
8. **Choosing u and k (4.5).** The choice of u barely changes the graph: ±0.01 F1 between the true u, a coarsened u, an irrelevant u, a copy of an X, and no u at all.
   - Smaller k is better.
   - A gain model trained on the main sweep, applied unchanged to this separate experiment, ranks candidates within a world with ρ = 0.60.
   - With an "abstain, use naive" fall-back, it is the only rule that does not lose to naive PC: 0.623 against 0.619.
   - In these worlds, naive PC beats every in-sample candidate on average.

## 1. What was run

| run | worlds | proxies per world | purpose |
|---|---|---|---|
| `rq4_diagnostics` (starter config, unchanged) | 72 | PCA, iVAE (k = q, q+1) | first look (iteration 0) |
| **`rq4_main`** | 300: 100 each of linear, additive, mlp | see below | 4.1, 4.3, 4.4, part of 4.5 |
| `rq4_calibration` | 576: 288 confounder-free, 288 confounded; linear and mlp | none, oracle k = q / q−1 / q+1, noisy oracle, PCA | 4.2 |
| `rq4_select_uk` | 50, role A only (linear, mlp) | iVAE × u ∈ {true, coarse2, irrelevant, xfunc}, plus VAE; k = 1..5; 2 seeds | 4.5 |
| `rq4_ood` | 80: scale-free graphs, Laplace noise, 5 environments, u roles A/B/C/D/E | PCA, iVAE (k = q, q+1) | out-of-distribution transfer (4.3) |

Worlds in `rq4_main` were drawn at random:

| knob | values |
|---|---|
| d | {10, 15, 20, 30} |
| q | {1, 2, 3} |
| children per confounder | {2, 3, 4, 6, 8, 12, 15, 20, 30}, capped at d |
| N | {500, …, 10000} |
| hidden strength | U(0.5, 2.5) |
| expected degree | {1, 2, 3} |
| noise share | {0.3, 0.5, 0.7} |
| u role | A 50%, B 25%, D 25% |
| modulation | variance / mean / both |
| environment strength | weak / medium / strong |

Each `rq4_main` world got:
- PCA and iVAE for k ∈ {q−1, q, q+1, q+2}, each with an in-sample encoder **and** a leave-pair-out encoder (5 feature blocks, i.e. 15 encoders). The iVAE in-sample encoder was also fitted with a second seed.
- A VAE with k = q (2 seeds).
- Noisy oracles at R² ∈ {0.8, 0.95, 0.99}.
- Learners: `pc_always` (Fisher-z, α = 0.01, max_k = 3) on every variant, and `pc_nodes` (the team pipeline) on the in-sample variants.

Totals: 3,712 jobs, 12,448 rows, 0 errors, about 1.6 h on 9 cores. The gain is always **skeleton F1 (latent projection) minus that of naive PC, on the same world and with the same learner**.

**New ground-truth-free signals.** They are in `src/cei_ivae/proxy/rq4.py`; the existing ones were kept.

| family | signals |
|---|---|
| spectrum | the existing MP-edge spectrum, plus: permutation-null z-score, participation ratio of the top eigenvector (`spec_pr`), top eigenvalue of the residual partial-correlation matrix (`pspec_top1`), and contrasts with naive X (`spec_drop`, `spec_ratio`, `top1_drop`, `pr_drop`) |
| graph change vs naive | `g_frac_removed`, `g_added`; `g_rm_tri_frac`: removed edges that sat in a naive triangle, i.e. confounder cliques; `g_rm_fp_frac`: removed edges whose endpoints share a latent footprint |
| encoder gap | `gap_edges`: edges(lpo) − edges(in-sample); `gap_jacc`; `gap_restored_frac`: share of the in-sample removals that lpo keeps |
| leakage without H | `leakfree`: R²(ẑ_ins given ẑ_lpo(i,j), X_i, X_j) − R²(ẑ_ins given ẑ_lpo(i,j)) |
| seed stability | `stab_cca`: mean canonical correlation between the blocks of two seeds; `stab_jacc` |
| edge growth | `eg_slope_rel`: edge-growth slope relative to the naive one |
| calibration only | two graph-aware nulls for the spectrum: a parametric SEM on a consistent DAG extension of the learned CPDAG (Dor–Tarsi), and an orientation-free Gaussian graphical model on the 2-hop skeleton |

Every validity number below comes with a 95% **cluster-bootstrap CI over worlds** (300 resamples). Proxies of the same world are not independent, so naive CIs would be too narrow.

## 2. The gain landscape (context for every other number)

![gain landscape](iter1/fig/gain_landscape.png)

| proxy, encoder, learner | mean gain in F1 | share of pairs with gain > 0 |
|---|---|---|
| noisy oracle (reference, uses H) | +0.10 | 0.71 |
| PCA, in-sample, `pc_always` | −0.23 | 0.10 |
| iVAE, in-sample, `pc_always` | −0.16 | 0.16 |
| VAE, in-sample, `pc_always` | −0.14 | 0.16 |
| PCA / iVAE, in-sample, `pc_nodes` | −0.10 / −0.07 | 0.31 / 0.33 |
| PCA / iVAE, **leave-pair-out**, `pc_always` | +0.01 / +0.01 | 0.44 / 0.44 |

- Linear worlds are the most favourable: iVAE lpo is positive in 59% of pairs. Additive worlds are the least: 31%.
- iVAE beats PCA in-sample (−0.16 vs −0.23), but the two are equal once leakage is removed by lpo. This fits the RQ3 invariance claim.
- **Mechanism of the losses.** With in-sample encoders, `pc_always` ends with *more* edges than naive (iVAE 46, PCA 53, VAE 45, against 39 for naive). Across pairs, the gain correlates ρ = −0.60 with the change in spurious *non-confounded* edges. Its correlation with the change in spurious *confounded* edges is −0.09. Collider opening (conditioning on ẑ = g(X) d-connects variables that both feed the encoder) is the dominant failure, ahead of thinning and residual confounding.

## 3. Sub-question 4.1: which signals carry information about the gain?

Unit: in-sample PCA / VAE / iVAE proxies with `pc_always` (2,512 pairs, 300 worlds, 13% with gain > 0).

![forest](iter1/fig/forest_ins_pc_always.png)

| signal (family) | pre-registered sign | Spearman ρ [95% CI] | AUROC for gain > 0 [95% CI] |
|---|---|---|---|
| `gap_edges` (encoder gap) | − (wrong, see text) | **+0.64 [0.59, 0.69]** | **0.88 [0.85, 0.90]** |
| `spec_drop` (spectrum) | + | +0.42 [0.33, 0.50] | 0.80 [0.73, 0.84] |
| `spec_ratio` (spectrum) | − | −0.40 [−0.48, −0.32] | 0.22 [0.18, 0.28] |
| `top1_drop` (spectrum) | + | +0.36 [0.29, 0.43] | 0.75 [0.69, 0.80] |
| `g_rm_tri_frac` (graph change) | + | +0.52 [0.46, 0.58] | 0.70 [0.65, 0.76] |
| `gap_restored_frac` (encoder gap) | − | −0.40 [−0.47, −0.33] | 0.27 [0.21, 0.33] |
| `spec_excess_naive` (*baseline: naive X only*) | | +0.35 [0.26, 0.44] | 0.77 [0.71, 0.82] |
| `g_edges_naive` (*baseline*) | | +0.40 [0.32, 0.48] | 0.68 [0.62, 0.74] |
| `eg_slope_rel` (edge growth) | − | −0.31 [−0.39, −0.23] | 0.38 [0.31, 0.45] |
| `stab_cca` (seed stability) | + | +0.20 [0.12, 0.27] | 0.63 [0.58, 0.68] |
| `heldout_neg_elbo` (ELBO) | − | −0.05 [−0.14, 0.05] | 0.46 [0.41, 0.54] |
| `copy_r2_max` (copy latents) | − | +0.09 [0.01, 0.16] | 0.56 [0.50, 0.62] |
| `fact_reject_rate` (factorization) | − | +0.16 [0.10, 0.21] | 0.54 [0.49, 0.58] |
| `spec_excess`, `spec_n_spikes` (raw spectrum) | − | +0.08 / +0.03 | 0.56 / 0.50 |
| *reference, uses H:* `span_r2` = R²(H given ẑ) | + | +0.34 [0.24, 0.42] | 0.77 [0.72, 0.82] |
| *reference, uses H:* `leak_edges` | − | −0.41 [−0.48, −0.33] | 0.22 [0.18, 0.27] |

How to read this:

- **The answer to the headline question is "yes, but…".** The spectrum *contrast* with naive X (`spec_drop`, `spec_ratio`) rank-correlates with the gain at |ρ| ≈ 0.4. The *raw* residual spectrum (`spec_excess`, `spec_n_spikes`) does not (|ρ| < 0.1).
- **Incremental validity** (`incremental_validity.csv`). Add one signal to the world-only features (N, d, naive edge count, naive spectrum excess, k) under leave-one-family-out. The baseline alone has AUROC 0.79.
  - `gap_edges` adds **+0.055**.
  - `g_added`, `spec_ratio` and `spec_drop` add about +0.015.
  - Everything else adds less than 0.01.

  The spectrum mostly tells you *how confounded the world is*, which you can already see without any proxy.
- **Within a world** (the proxies of one dataset; what matters for *choosing* a proxy):
  - `gap_edges`: +0.49 (positive in 84% of worlds).
  - `g_added`: −0.66.
  - `gap_jacc`: −0.65.
  - `g_frac_removed`: −0.49.
  - `pspec_top1`: −0.36.
  - `spec_drop`: +0.05 (no information).
  - ELBO: +0.25 and copy score: +0.29. These only track k: more latents means a better fit and a worse graph.
- **The encoder-gap sign was pre-registered wrong.** I expected the gap to measure *thinning* (lpo restores deleted true edges, so a larger gap means a worse in-sample graph). The data says the opposite. The in-sample graph is usually *denser* than the lpo graph (collider opening), so `gap_edges` < 0 flags the failure. In the top quintile of `gap_edges`, 53% of pairs have gain > 0; in the bottom quintile, 0%. `gap_restored_frac`, which does measure thinning, has the expected sign and is weaker.
- **The other learners.**
  - With `pc_nodes` (the team pipeline), the best predictors are world-only: naive edge count AUROC 0.77, `spec_excess_naive` 0.73. The proxy signals add little: `g_rm_tri_frac` 0.74, `spec_drop` 0.72, `gap_edges` 0.61. Latents-as-nodes leak less, so the encoder gap has less to see.
  - For the lpo graphs, the best signal is `g_frac_removed` (AUROC 0.75), then `spec_drop` (0.69) and `pspec_top1` (0.68).
- **M1 versus M2, the key contrast.**

  ![within-world contrast](iter1/fig/within_world_contrast.png)

  For noisy oracles (no M2), the residual-confounding signals behave as the theory says. Within a world: `spec_excess` ρ = −0.52, `eg_slope` −0.51, `g_frac_removed` +0.73. For learned proxies, `spec_excess` is flat and `g_frac_removed` flips sign. **The residual spectrum and edge growth are M1 detectors.** They become useful again once M2 is removed (lpo, or proxies that are not functions of X).

## 4. Sub-question 4.2: is the spectrum well calibrated?

Setup (`rq4_calibration`, 576 worlds). Confounder-free worlds (q = 0) and confounded worlds conditioned on the oracle with every confounder, all but one, or none, so that the number left uncaptured is known. Settings: d ∈ {10, 20, 30}, degree 1–4, ER and scale-free graphs, N ∈ {1000, 5000, 20000}, linear and mlp.

![calibration](iter1/fig/calibration_fpr.png)

| rule for "residual confounding present" | false positives with nothing left (nominal 5%) | power with ≥ 1 confounder left |
|---|---|---|
| Marchenko–Pastur edge (`spec_n_spikes` > 0) | **100%** | 100% (not informative) |
| column-permutation null | **100%** | 100% |
| graph-aware SEM null on the learned graph (Dor–Tarsi extension) | 33–81%; rises with degree | 61–87% |
| orientation-free GGM null on the 2-hop learned skeleton | 7–14% | **7–10% (no power)** |
| SEM null on the **true** DAG (not available in practice) | 4% linear / 62% mlp | 56–67% linear |

- **The count of MP spikes does not track the number of uncaptured confounders.** The mean is 5.2 with none left and 4.7–5.0 with 1–3 left. A sparse DAG alone produces several eigenvalues above the MP edge, and at d ≤ 30 the low-rank part of the confounders is not separated from the DAG's spectrum. Frot et al. rely on *pervasiveness* for that separation, and it does not hold here.
- **Why graph-aware nulls fail with an estimated graph.**
  - With the true DAG the linear null is calibrated. My first version, with an inconsistent DAG extension that created v-structures, had z-scores up to 30 under H0; the Dor–Tarsi fix reduced this but did not remove it.
  - The orientation-free GGM null is roughly calibrated, but its power is gone. PC has already converted the residual confounding into extra edges, and the null fitted on that graph reproduces them.
  - This is a structural limit, not a tuning issue. **A null learned from the same data cannot see confounding that the learner has absorbed into the graph.**
- **What does work is relative comparison on the same data.** `spec_excess` is larger with k = q−1 than with k = q in 86% of worlds, and larger for naive X than for the oracle in 90%. `pspec_top1` does so in 80%. The MP spike count does so in 9% (useless).
- **Does the spectrum detect a too-small k?** Only relatively: compare k with k+1 on the same data (86%). In absolute terms it does not (AUROC 0.46–0.60).

## 5. Sub-question 4.3: do the signals transfer?

![transfer](iter1/fig/transfer_ins_pc_always.png)

The sign and threshold are fixed on one family, then applied unchanged to another (balanced accuracy for gain > 0).

| signal | in-family | off-family, mean | off-family, worst |
|---|---|---|---|
| `gap_edges` | 0.76–0.82 | **0.74** | 0.65 (linear → additive) |
| `spec_drop` | 0.66–0.75 | 0.64 | 0.51 (linear → additive) |
| `spec_excess_naive` | | 0.62 | 0.52 |

The same check over other axes (off-diagonal mean / worst balanced accuracy for `gap_edges`):
- u role: 0.78 / 0.75
- d bucket: 0.80 / 0.74
- N bucket: 0.81 / 0.80
- pervasiveness: 0.76 / 0.70
- PCA ↔ iVAE: 0.79 / 0.78

The spectrum transfers worse along every axis; its worst value is 0.58–0.61.

**Per-family validity** (AUROC; additive / linear / mlp):

| signal | additive | linear | mlp |
|---|---|---|---|
| `gap_edges` | 0.83 | 0.90 | 0.86 |
| `spec_drop` | **0.59** | 0.81 | 0.78 |

The spectrum fails in additive worlds, where linear residuals miss most of the dependence.

**Out-of-distribution test (`rq4_ood`).** Scale-free graphs, Laplace noise, 5 environments, u roles including the invalid collider u (C) and H ≈ f(u) (E). None of these appear in the main sweep. Single-signal validity there:

| signal | Spearman ρ [95% CI] | AUROC [95% CI] |
|---|---|---|
| `gap_edges` | 0.65 [0.53, 0.77] | 0.90 [0.82, 0.96] |
| `spec_drop` | 0.29 | 0.79 [0.63, 0.90] |
| `eg_slope_rel` | −0.49 | 0.19 |

Models trained on the whole main sweep, tested unchanged (AUROC):

| features | logistic | GBM |
|---|---|---|
| world-only baseline | 0.82 | 0.87 |
| spectrum | 0.81 | 0.84 |
| encoder gap | **0.93** | **0.94** |
| all signals | 0.91 | **0.95** |

Weak spots: role B (n = 48; 0.70–0.78) and mlp for the world-only baseline (0.56–0.78).

## 6. Sub-question 4.4: do signals combine?

Leave-one-family-out, predicting gain > 0 (AUROC) and the gain itself (Spearman of a regressor):

| features | AUROC, logistic / GBM | Spearman of the regressor |
|---|---|---|
| world-only baseline | 0.75 / 0.74 | 0.58 |
| spectrum family | 0.73 / 0.73 | 0.52–0.56 |
| graph-change family | 0.67 / 0.64 | 0.47–0.54 |
| encoder-gap family | **0.83** / 0.81 | 0.69–0.70 |
| all signals | 0.82 / 0.82 | **0.76–0.78** |
| all signals + baseline | 0.80 / 0.81 | 0.75–0.77 |

With leave-one-u-role-out the numbers are similar or slightly higher (all signals 0.83–0.86).

- **For the sign of the gain, the combination does not beat the encoder gap alone.** For the size of the gain it does: +0.07 Spearman.
- There is mild overfitting to the generator. Adding the world-only features to all signals lowers the leave-one-family-out AUROC a little.
- **Reliability (logistic, leave-one-family-out).** Predicted probabilities follow observed frequencies up to about 0.3; the top decile predicts 0.64 against 0.54 observed (`iter1/fig/reliability_logit.png`).
- **Decision value is small**, because in-sample augmentation is so rarely positive. "Use the augmented graph only when P(gain > 0) > 0.5" gives F1 0.521, against 0.518 for always-naive and 0.330 for always-augmented. It uses the proxy in 2–7% of cases, with a precision of 0.55–0.74. Choosing per world among {naive, in-sample, lpo} gives 0.534, against naive 0.518, lpo-always 0.530, and an oracle choice of 0.552 (`decision_three_way.csv`).

## 7. Sub-question 4.5: can the signals choose u and k?

Setup (`rq4_select_uk`, 50 role-A worlds). 25 candidates per world: iVAE with u ∈ {the world's u, its levels merged into two groups, an irrelevant random label, a binned noisy copy of one X} plus a VAE, each with k = 1..5. Each candidate was trained with 2 seeds.

![selection](iter1/fig/selection.png)

| selection rule | mean F1 | share of worlds beating naive |
|---|---|---|
| best candidate or naive (oracle) | 0.638 | |
| **gain model from the main sweep, with "abstain, use naive"** | **0.623** | 8% |
| naive PC | 0.619 | |
| best candidate (oracle) | 0.560 | |
| argmin `g_added` | 0.526 | |
| gain model, always pick one | 0.521 | |
| argmin `eg_slope` | 0.460 | |
| true u, k = q (needs the truth) | 0.432 | |
| random candidate | 0.403 | |
| argmin residual `spec_excess` | 0.392 | |
| argmax R²(H given ẑ) (needs the truth) | **0.378** | |
| true u, k by best held-out ELBO (common practice) | **0.373** | |

- **u barely matters for the X–X graph.** Mean F1 is between 0.397 and 0.410 for every u, including an irrelevant one and no u at all (VAE). The true u raises R²(H given ẑ) only slightly: 0.593 vs 0.57–0.58 in linear worlds, 0.392 vs 0.36–0.38 in mlp worlds.
  - No signal separates valid u (true, coarse2) from invalid u (irrelevant, xfunc) well. The best is `ux_reject_rate` (mean within-world AUROC 0.62); it catches the irrelevant u but not the X copy. The truth-based R²(H given ẑ) only reaches 0.72.
- **k: smaller is better, even below q.** F1 falls from k = q−1 to k = q+2 in both families.
  - Rules that reward capturing more of X (maximum R²(H given ẑ), best ELBO, smallest residual spectrum) all pick large k and do **worse than a random pick**.
  - This is the sharpest "plausible but fails" result of the session, and it weakens the idea that R²(H given ẑ) is the right *selection* target for in-sample encoders. RQ3's claim may still hold once leakage is removed.
- **The gain model transfers.** Trained on `rq4_main` (in-sample signals only), it ranks the 25 candidates of a world with mean ρ = 0.60 against their F1. The best single signal, `g_added`, reaches −0.64. The encoder gap was not computed in this experiment (it would need 15 × 25 encoders per world).

## 8. Signals that look plausible but fail

| signal | why it fails |
|---|---|
| raw residual spectrum (`spec_excess`, `spec_top1`, `spec_n_spikes`) | Absolute ρ with the gain below 0.1. It is not calibrated in absolute terms, and it points the wrong way for selection. |
| Marchenko–Pastur and permutation nulls | 100% false positives on confounder-free sparse DAGs |
| held-out ELBO | AUROC 0.46. Selecting k by ELBO is worse than random. |
| copy-latent score | AUROC 0.56. Within a world it only tracks k. |
| factorization of ẑ given u, u–X residual dependence | AUROC 0.54–0.62. Cannot tell an X copy used as u from a valid u. |
| seed stability (span CCA, graph Jaccard) | AUROC 0.60–0.63 |
| raw edge growth with N (`eg_slope`) | AUROC 0.58. It works for noisy oracles (within-world ρ = −0.51), not for learned proxies. |
| R²(H given ẑ) and MCC as selection targets (they use the truth) | They select large k and do worse than random |

## 9. Caveats

- **α and the tests.** Everything uses Fisher-z at α = 0.01 and max_k = 3. The validity of `gap_edges` at other α, and with GCM or KCI, is untested.
- **Training budget.** The iVAE uses the `fast` preset. Its R²(H given ẑ) is about 0.40 on average, close to PCA's. A better-trained iVAE could change the base rate of gain > 0, though probably not the leakage story.
- **Cost of the encoder gap.** It needs a leave-pair-out encoder: 15 extra fits with 5 blocks. Its cheap surrogate, the PCA encoder gap, reaches AUROC 0.82 for the iVAE gain (0.78 out of distribution; `pca_gap_surrogate.csv`). Using the lpo graph directly is often as good as diagnosing the in-sample one (§6).
- **Gain target.** Only skeleton F1 was used. Targets based on spurious and missed edges are in `validity_*_gain_proj_fp.csv` and `validity_*_gain_proj_fn.csv`. For example, `gap_edges` correlates ρ = −0.74 with the change in spurious edges and −0.50 with the change in missed edges.
- **Pre-registration.** Expected signs were written in `SIGNALS` (in `rq4_analysis.py`) before the main analysis. Two of them were wrong: `gap_edges` (explained in §3) and `g_frac_removed` (positive for noisy oracles, negative for learned proxies).
- **Scope.** Synthetic data only (sub-question 4.6, real data, not attempted).

## 10. Suggested next steps

1. **Turn the encoder gap into the RQ4 diagnostic of the paper.** Test it at α ∈ {0.001, 0.05}, with GCM, and on `pc_nodes`. Add a proposition: in the linear case, the expected number of collider-opened edges is a function of the leakage δ_ij. That ties the gap to the M2 term of the conjecture in the research plan.
2. **Revisit the spectrum for lpo proxies only.** Once M2 is removed, the spectrum should become an M1 detector again (it does for noisy oracles). Check whether it then selects k sensibly.
3. **Feed RQ3.** At matched leakage, PCA and iVAE give the same gain; the per-(world, k) gains co-move with Spearman 0.86. Matching on R²(H given ẑ) alone, without leakage, picks the wrong proxies.
4. **Selection with the encoder gap.** Add PCA-lpo gaps (cheap) to `rq4_select_uk` and test whether choosing k by `gap_edges` approaches the oracle.
5. **Calibration.** A sparse-plus-low-rank null (Chandrasekaran-style) might restore absolute calibration in pervasive regimes (large d). Not worth it at d ≤ 30.

## Reproduce

```bash
# environment used here: python3.14 venv at .venv (pyproject asks for <3.13; installed deps directly, PYTHONPATH=src)
PYTHONPATH=src .venv/bin/pytest -q tests/test_proxy.py tests/test_rq4.py
.venv/bin/python scripts/rq4/rq4_sweep.py --name rq4_main --n-per-family 100 --workers 9            # ~1.6 h
.venv/bin/python scripts/rq4/rq4_calibration.py --workers 1 --seeds 2 --mechanisms linear mlp       # ~40 min
.venv/bin/python scripts/rq4/rq4_select_uk.py --n-per-family 25 --families linear mlp --workers 9   # ~25 min
.venv/bin/python scripts/rq4/rq4_sweep.py --name rq4_ood --n-per-family 40 --families linear mlp --seed 11 \
    --roles A B D E C --fixed '{"graph":"sf","noise":"laplace","n_envs":5}' \
    --kinds '{"pca":{"lpo":true},"ivae":{"lpo":true,"seed2":true}}' --ks q q+1 --workers 9            # ~25 min
.venv/bin/python scripts/rq4/rq4_analysis.py --out docs/rq4/iter1                                    # ~6 min
.venv/bin/python scripts/rq4/rq4_calibration_analysis.py results/proxy/rq4_calibration docs/rq4/iter1
.venv/bin/python scripts/rq4/rq4_select_analysis.py
.venv/bin/python scripts/rq4/rq4_extra.py results/proxy/rq4_main docs/rq4/iter1 results/proxy/rq4_ood
.venv/bin/python scripts/rq4/rq4_figures.py docs/rq4/iter1
.venv/bin/python scripts/rq4/report_to_pdf.py docs/rq4/session_report_2026-11-27_iter_1.md   # needs python-markdown + Google Chrome
```

New code:
- `src/cei_ivae/proxy/rq4.py`: signals, graph-aware nulls, alternative u, RQ4 job.
- `scripts/rq4/`: sweep, calibration, selection, analysis, figures.
- `tests/test_rq4.py`: 4 tests.

Existing shared code in `src/cei_ivae/proxy/` was not modified. Raw results are in `results/proxy/rq4_*` (git-ignored).
