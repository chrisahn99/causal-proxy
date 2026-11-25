# iVAE → PC on benchmarks with a known graph: what we tested and what we learned

Benchmark batch (Marcos), CEI project. Results as of 25 Nov 2026. Detailed tables, commands and file locations:
[STATUS.md](STATUS.md). This report explains each experiment: the question it asks, how it was run, and what it
answers.

## Summary

We ran the iVAE → PC pipeline on five benchmarks whose causal graph is known: B01, G01, G04, P03 and B09. B06 was
not done. We hid nodes on purpose to create confounders whose truth we know. We also built derived data in the
one regime where the theory says the pipeline should work.

**Across about 16 000 pipeline runs, the pipeline almost never beats plain PC on the observed variables.** It wins
in 15 % of the settings on the benchmarks and in 6 % on the derived data. The only consistent win, on G04, is
not explained by the latent recovering the hidden cause.

We identified five distinct failure mechanisms, listed in section 3. The most important new one: **even when the
auxiliary variable u satisfies the identifiability conditions by construction, the iVAE does not use it.** The
latent then carries almost nothing of the hidden cause (median span R² 0.01).

No-truth signals can warn that the pipeline is about to lose. None of them can tell us yet when it will help.

## 1. Setup

**Pipeline.** An iVAE (or a plain VAE when u = none) learns k latents ẑ from the observed table x. PC then runs
on [ẑ, x], with tiers that let latents cause observed variables but not the reverse. Optionally, u enters PC as a
context node, CD-NOD style. The two settings a user has to choose are u and k. The CI test is a third choice
(Fisher-z, which is linear, or RCIT, which is non-linear).

**Benchmarks.** We only use data with a published graph. Each benchmark keeps its reference type, and types are
never pooled.

| id | source | reference type | graphs × rows × variables | role |
|---|---|---|---|---|
| B01 | SynTReN (gene-network simulator) | exact DAG | 10 × 500 × 20 | biology-like simulator |
| G01 | GraN-DAG ER, Gaussian-process mechanisms | exact DAG | 50 × 1000 × 10 | non-linear, clean |
| G04 | CSuite large_backdoor | exact DAG | 1 × 2000 × 9 | small, designed confounding |
| P03 | Causal Chambers wind tunnel | physical model | 2 × 1978 × 12–13 | real physical system |
| B09 | BEELINE GSD | cyclic | 1 × 2000 × 19 | network with feedback loops |
| G01_D | G01 graphs, data redrawn by us | derived DAG | 92 × 2000 × 9 | regime required by the theory |

None of the published benchmarks has an auxiliary variable u, so the pipeline runs there with u = none. The
derived data (G01_D) add one. They are flagged as derived and never pooled with the benchmarks.

**How we score.**

* **F1 of the skeleton** against the right target. When we hide nodes, the right target is the latent projection
  onto the observed variables: a method that only sees x cannot do better.
* **Confounded pairs linked**: the share of pairs that share a hidden cause and that the method wrongly connects.
  This is what deconfounding should reduce.
* **Span R²** and **MCC**: how much of the true hidden cause H the latents recover. These two need the truth.
* **Reference methods on the same data**: naive PC on x, FCI on x, and three oracles. The oracles are PC on
  [H, x] with the true H, PC with H plus noise, and PC with the best linear function of x for H.
* **Paired comparison**: each pipeline setting is compared with naive PC on the same dataset with the same CI
  test. The pipeline "wins" if its F1 is higher.

## 2. The experiments

### E0. Are the benchmarks what they claim to be?

**Question.** Before scoring anything: is the adjacency convention right (does `A[i,j] = 1` mean i → j)? Does the
shipped CPDAG match the DAG? Are the data consistent with the graph?

**Design.** We recomputed the CPDAG from each DAG. We checked, on the data, that pairs the graph calls
independent have a partial correlation close to 0 under one orientation convention and not the other.

**Answer.** The conventions are right for every archive. On G01, 4 of 50 graphs look reversed to the linear check,
which we attribute to the non-linear mechanisms. **B01 has a defect.** In all 10 networks, some root genes are
almost copies of each other (|Spearman| ≈ 0.96). A complete DAG would make roots independent, so B01 has a
common cause that its reference omits.

### A. How well does PC do with nothing hidden?

**Question.** What is the ceiling of the second half of the pipeline? If PC fails on the full data, latents
cannot rescue it.

**Design.** Naive PC and FCI on the full graphs, Fisher-z and RCIT, α ∈ {0.001, 0.01, 0.05}.

**Answer.**

| | F1 with Fisher-z | F1 with RCIT |
|---|---|---|
| G01 | 0.70 | **0.83–0.91** |
| G04 | 0.82–0.95 | **0.94–1.00** |
| B01 | 0.34 | 0.25–0.34 |
| P03 | 0.26–0.33 | 0.07–0.16 |
| B09 | 0.42 | 0.20–0.30 |

* **The CI test is the largest single factor we measured.** On non-linear data (G01, G04), RCIT adds up to 0.2
  F1. On B01, P03 and B09 it does worse. So the test has to be chosen from the data, next to u and k.
* α barely moves F1, and FCI gives the same skeleton as PC.
* Scoring orientation against the CPDAG instead of the DAG matters: on G01 it gives 0.60 instead of 0.41,
  because part of the "errors" are edges that no method can orient from observational data.

### A2. Why does PC fail on B01?

**Question.** B01 is the most biology-like benchmark, and PC reaches only F1 0.34 there. Is that hidden
confounding, non-linearity, or something else?

**Design.** Three tests. First, add the missing common cause of the root blocks and rescore against the best
reachable skeleton. Second, run RCIT, to test non-linearity. Third, remove the near-deterministic genes, and
compare with removing the same number of random genes.

**Answer.**

* The missing common cause explains only a little: F1 rises from 0.34 to 0.39.
* Non-linearity is ruled out, at least for RCIT, which does not help.
* **Near-determinism explains part of it.** A median of 8 of the 20 genes are almost exact linear functions of
  the others (R² > 0.95). Removing them gives F1 0.54, against 0.48 when random genes are removed.
* Together these explain less than half of the gap with G01. The rest is open (SynTReN saturation? n = 500 too
  small?).

### C. Does the pipeline recover a hidden confounder whose truth we know?

**Question.** This is the central question. Hide one or two root nodes that each have at least 2 children, so
they become true hidden confounders. Does the pipeline then find a better graph than naive PC, and does its
latent recover the hidden root? Which k works: the true k, or the k chosen by the ELBO?

**Design.** Up to 3 root choices per graph, with k = 1 or 2 hidden nodes. VAE with u = none (there is no u in
these data), k = true or chosen by ELBO in 1–5, 10 seeds, α ∈ {0.01, 0.05}, Fisher-z (and RCIT on G01 and G04).
In total: B01, 54 datasets and 2 160 runs; G01, 135 datasets and 10 800 runs; G04, 1 dataset and 80 runs.

**Answer.**

| | naive PC | oracle with the true H | pipeline, k = true | pipeline, k by ELBO |
|---|---|---|---|---|
| B01, 1 hidden node (Fisher-z) | 0.31 | 0.32 | 0.29 (ΔF1 −0.02, wins 43 %) | 0.25 |
| G01, 1 hidden node, Fisher-z | 0.64 | 0.65 | 0.58 (−0.06, wins 13 %) | 0.49 |
| G01, 1 hidden node, RCIT | 0.81 | **0.85** | 0.75 (−0.06, wins 24 %) | 0.66 |
| G04, 1 hidden node, Fisher-z | 0.875 | 0.875 | **0.96 (wins in 10/10 seeds)** | 0.56 |

(F1 at α = 0.01. With 2 hidden nodes the pipeline loses about twice as much.)

* **The pipeline thins the graph.** It links fewer confounded pairs than naive PC, but it removes more true edges,
  so F1 goes down. A perfect *linear* encoder does the same (oracle "best linear f(x)"). So the problem is not a
  badly trained VAE. Conditioning on anything computed from x removes true edges.
* **The two benchmarks fail for different reasons.** On B01, H can be recovered almost exactly from x (R² 0.95),
  and conditioning on ẑ = g(x) still erases true edges: this is **over-conditioning**. On G01, a hidden root with
  2–3 children leaves a weak trace: even a supervised regression recovers only 40–55 % of H, and the VAE recovers
  9–21 %. This is a **poor proxy**, which leaves residual confounding.
* **There is something to win.** On G01 with RCIT, the true H drops the confounded pairs linked from 0.62 to 0.03
  and raises F1 to 0.85. With Fisher-z, even the true H does not deconfound non-linear data.
* **The ELBO picks too many latents** (about 3 for 1 hidden node) and gives the worst graphs. A better latent by
  MCC does not give a better graph either.
* **G04 is the one consistent win, and it is not deconfounding.** With Fisher-z, the true H does not remove the
  confounded link, but the latent does, while keeping every true edge. The latent is therefore not acting as a copy
  of H. This is one dataset, to be investigated, not evidence that the method works.

### S. Stress tests: real physics (P03) and a cyclic network (B09)

**Question.** How does the pipeline behave outside clean simulated DAGs? P03 is a real physical system measured
over time. B09 has feedback loops, which PC's assumptions forbid.

**Design.** Full data, nothing masked by us. For P03 we keep one settled sample per load regime, about 2 000
nearly independent samples, and merge the two fan loads that are identical in every regime. Then the pipeline with
u = none, k = 1 or by ELBO, 3 seeds, Fisher-z and RCIT.

**Answer.**

* **P03 has a real hidden cause that the reference omits: atmospheric pressure.** It drifts over the 13 h and
  drives all four pressure sensors. If the reference includes it, naive PC's F1 rises from 0.21–0.30 to
  0.54–0.64.
* **The latents find it without supervision.** With k by ELBO, one latent tracks the barometer at |corr|
  0.97–0.99. It is the first interpretable physical factor recovered on real data in this project. A single latent
  (k = 1) copies the fan load instead.
* **The graph does not improve.** The barometer is itself observed, so a latent that copies it gives PC nothing
  new. With Fisher-z the pipeline is level with naive PC (±0.05). With RCIT it is worse everywhere, and the graphs
  are very sparse.
* On B09 the pipeline loses (Fisher-z 0.39 against 0.42; RCIT 0.07–0.10 against 0.25).

### D. Does the pipeline work in the regime the theory requires?

**Question.** Experiments A–C never gave the method a u. According to the theory, and to Chris's literature review
("Auxiliary variables make or break iVAE discovery"), iVAE + PC is defensible only when three conditions hold:

1. The latents are pure confounders that the auxiliary variable u modulates.
2. u is a context node of PC.
3. The CI tests are non-parametric.

If we build data where all three hold, does the pipeline work? Does the true u beat a random u? Can a no-truth
diagnostic tell them apart?

**Design.** We keep the 46 G01 graphs and the same hidden root as in C, and redraw the data with linear mechanisms
and 2 000 rows. The noise of the hidden root changes across 10 environments, in one of two ways:

* **variance-only**: the identifiable recipe;
* **mean-only**: provably not identifiable, used as a contrast.

There are three candidates for u: `env` (the truth), `batch` (a random label, as a negative control) and none. We
cross them with k = 1 (the true value), u as a PC node or not, Fisher-z and RCIT, and 3 seeds. In total: 92
datasets and 2 760 runs, plus a 240-run pilot with k = 2.

**Answer.**

| F1 at α = 0.01 | variance-modulated | mean-modulated |
|---|---|---|
| naive PC | 0.88 | 0.88 |
| oracle PC with the true H | **0.97** | **0.97** |
| pipeline, no u | 0.77 | 0.77 |
| pipeline, u = env (the true u) | 0.77 | 0.77 |
| pipeline, u = env + u as a PC node | 0.77 | 0.77 |
| pipeline, u = batch (random) | 0.78 | 0.77 |

* **The pipeline loses in every variant** (ΔF1 −0.10 to −0.13), even though the oracle shows a 0.09 gain is
  available.
* **The iVAE does not use u.** The latent's span R² is 0.157 with the true u, 0.131 with the random one and 0.134
  without u. Its **median is 0.01**: in most datasets, the latent has nothing to do with H.
* **The u node does not change the observed skeleton**, even in the runs where it gets edges.
* **A diagnostic partly detects the right u.** `lambda_min_snr_var` measures how much u modulates the latents'
  variance, and 1 means no modulation. Its median is 1.51 with the true u and 1.06 with the random one. It tells
  them apart with an AUC of 0.69, so the modulation is detected, but weakly.
* **Two pilot findings were wrong**, and the full run shows that 8 datasets were not enough. In the pilot, the ELBO
  tracked latent quality; on the full run it does not. `redundancy_max` changed sign.

This is the most important result of the batch. Before tuning u or k, we must understand why the iVAE ignores a
u that satisfies its own identifiability conditions. Possible causes are training length, how the prior is
parametrised, and how strong the modulation is compared with the observation noise.

### Sig. Can no-truth signals predict when to trust the pipeline?

**Question.** The library must pick u and k on new data without a known graph. Is there a signal, computable
without the truth, that predicts whether the pipeline beats naive PC on a given dataset?

**Design.** The unit is one pipeline setting on one dataset, averaged over its seeds: 1 296 settings on B01 and
G01, and 1 000 on the derived data. The signals fall into four groups:

* **seed agreement**: of the skeleton and of the latents;
* **graph shape**: the ratio of pipeline edges to naive-PC edges, and the share of undirected edges;
* **model**: held-out ELBO, active units, the number of latents;
* **data and u**: near-determinism, non-linearity, the strength of the modulation by u, and how much a latent
  copies an observed variable.

The validation is grouped by graph, and by benchmark for the transfer test: train on one benchmark, test on the
other.

**Answer.**

* **The signals predict how much the pipeline loses, not when it wins.** The best ones are skeleton seed agreement
  (AUC 0.69) and the edge ratio (AUC 0.70). Both are partly mechanical: when the pipeline barely changes naive
  PC's graph, it barely loses.
* **Fewer latents means more wins** (AUC 0.33 for the number of latents, read inversely).
* **A depth-2 tree reaches a balanced accuracy of 0.62** (0.50 is chance). It transfers from B01 to G01 (0.62)
  but not the other way (0.51). On the derived data it does worse than chance (0.40), because there are almost no
  wins to learn from.
* **Stable latents are not correct latents.** On G01, latents that agree across seeds carry *less* of H. A
  plausible reading: they settle on the dominant direction of x, which is not the hidden root.

## 3. Failure mechanisms we identified

| # | mechanism | where we saw it | what it looks like |
|---|---|---|---|
| 1 | **Over-conditioning**: ẑ is computed from the variables being tested | B01, and the "best linear f(x)" oracle everywhere | confounded links drop, but true edges drop more |
| 2 | **Poor proxy**: x carries only a weak trace of H | G01, G01_D | low span R², residual confounding |
| 3 | **Linear test on non-linear data**: conditioning cannot deconfound | G01 with Fisher-z | even the true H does not help |
| 4 | **u ignored**: the iVAE does not exploit a valid u | G01_D | true u = random u = no u |
| 5 | **Too many latents**: the ELBO overestimates k | every masking experiment | worst F1 of all variants |
| 6 | **Redundant latent**: the latent copies an observed variable | P03 (barometer, fan load) | interpretable latent, unchanged graph |

There are also two **benchmark defects** that look like method failures. B01 has near-deterministic genes and a
root common cause that its reference omits. P03's reference omits the atmosphere. When a benchmark disagrees with
the method, the benchmark has to be checked first.

## 4. What this means for a library that picks u and k

What we can defend today:

* **k**: do not use the ELBO to choose k. It consistently overestimates k, and every extra latent costs F1. The
  smallest plausible k was always the least harmful.
* **CI test**: choose it from the data. A quick check for non-linearity, comparing RCIT and Fisher-z on naive PC,
  changes F1 more than any choice of u or k.
* **u**: `lambda_min_snr_var` and `lambda_min_snr_mean` detect whether a candidate u modulates the latents at all.
  This can reject useless candidates, such as a random label, but it cannot yet confirm a good one.
* **Warnings**: if the pipeline's graph is unstable across seeds, or differs a lot from naive PC's, do not trust
  it. A latent that is almost a copy of an observed variable (`redundancy_max` ≈ 1) cannot deconfound anything.
* **Default**: report naive PC next to the pipeline, always. Across these benchmarks the pipeline did not beat it in
  about 85 % of the settings.

What we cannot do yet: predict that the pipeline will *help*. Wins are too rare to learn from.

## 5. Limitations

* Masked roots are a specific kind of confounder: a root with 2–3 children, which leaves a weak trace. A hidden
  cause with more children may be easier to recover.
* The derived data use linear mechanisms, one modulation strength and 10 environments.
* G04 is a single dataset. P03 and B09 are 2 graphs and 1 graph.
* KCI, the reference non-parametric test, was too slow on a laptop: more than 9 min for one B01 graph. RCIT is its
  approximation.
* Several masked datasets come from the same graph. Wilcoxon p-values therefore overstate the evidence. Wins and
  losses are reported per dataset and validation is grouped by graph to limit this.
* B06 was not run.

## 6. Next steps (proposed)

1. **Why does the iVAE ignore u (experiment D)?** Study the simplest case: one hidden root, linear children,
   strong variance modulation. Vary training length, prior parametrisation and modulation strength until span R²
   rises. Nothing else about u can be tested before this works.
2. **G04**: find out what the winning latent encodes, since it is not H.
3. **Hidden causes with more children** (5–10), where x carries a stronger trace of H, to separate mechanism 2
   from the others.
4. **A no-truth stand-in for the recoverability ceiling** R²(H | x). This quantity separates over-conditioning
   from a poor proxy, but computing it needs H.
5. B06, once its sub-network rule is decided.
