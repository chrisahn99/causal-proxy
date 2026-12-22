# Common experimental ground: implementation and code audit

Branch `common-ground`. This branch implements the harmonization described in *Common experimental ground: learned
proxies* (18 Dec 2026, "the spec"). The spec was written from the RQ1 to RQ4 reports only. Every claim it takes
from those reports was checked against the code and outputs that produced it, on these branches:

| RQ | branch audited | main code |
|----|----------------|-----------|
| RQ1 | `experiments/rq1`, `exp/rq1xrq2-lpo-correction` | `scripts/rq1/`, `src/cei_ivae/proxy/correction*`, LRpS (`scripts/rq1/lrps.py`) |
| RQ2 | `experiments/rq2`, `exp/rq1xrq2-lpo-correction` | `experiments/rq2/`, `scripts/rq2_*.py`, the leave-pair-out (LPO) and FA encoders |
| RQ3 | `experiments/paul` (= `experiments/rq3`, `rq3/`) | `RQ3_Ruche_2026-12-11/` (own generator `design.py`, `skeleton.py`), `rq3_fixed_recovery/` |
| RQ4 | `experiments/marcos` | `src/cei_ivae/benchmarks/` (ported here unchanged) |

The branch starts at `origin/main`, merged with `exp/rq1xrq2-lpo-correction`. Everything here runs in the shared
package `cei_ivae.proxy`, so all four RQs now share one generator, one set of learners, one scorer and one
aggregation.

Two PDFs accompany this file:

- `docs/report/common_ground_guide.pdf`: how to run experiments on this ground, for colleagues.
- `docs/report/common_ground_session_report.pdf`: what was done during the 18–22 Dec session.

Sections 1 and 2 matter most for the paper: Section 1 corrects the spec, Section 2 says what was built. The rest
is reference.

---

## 1. Corrections to the spec (found in the code)

Each item gives the spec's claim, what the code actually does, and what this branch does about it.

### 1.1 Protocol bugs fixed here

1. **The N-curves did not use the same worlds.** The generator draws its random numbers in an order that depends on
   `n_samples`. The same seed at another N gives the same graph but *different* environment parameters and weights.
   This was verified directly; `test_nested_n_is_the_same_world` covers it. RQ1's N-curves therefore mixed parameter
   draws with sample size.
   **Fix:** `ProxyDataConfig.n_eval` draws the world once at `n_samples` (20000) and scores it on the first `n_eval`
   rows, re-standardised. `world_id` is the id at the full N, and all aggregation is by world. Dataset ids of older
   configs are unchanged.
2. **FCI was scored with `<->` counted as an edge.** The spec says the opposite: a `<->` mark means "no edge between
   observed variables". The shared code (`proj_*` columns) projected any mark to an edge.
   **Fix:** new `skel_*` columns score each method by its output type (§3.2). The `proj_*` columns are kept for
   backward compatibility, as the "any mark" variant.
   **Observation:** at finite N, FCI marks some *true* edges `<->`. This happens even with oracle H as nodes and no
   tiers, so the spec's rule costs FCI recall. Report all three variants for the PAG methods: lenient (`skel_*`),
   strict (`skel_*_strict`, where `o-o` also counts as no edge), and any mark (`proj_*`).
3. **No learner was ever given u.** In RQ1, RQ2 and RQ3, u reached only the encoder. RQ3's PC data had a constant u.
   **Fix:** `condition_on_u: true` gives u to every learner, as an exogenous context:
   - `pc_always` and GCM/KCI use the one-hot columns *without* the first level.
   - `pc_nodes` and `fci_nodes` use a custom causal-learn CI test (`cg_context`, `ContextCIT`). u enters every
     regression linearly. Tests of u itself use an F-test (Fisher-z) or a Bonferroni ANOVA on the residual and the
     squared residual (nonparametric tests).
   - JCI-FCI puts u in tier 0.
   - The score-based methods (GES, LRpS, R²-sort) partial u out first (`baselines.partial_out`).
4. **One-hot u inside the RFF features made GCM worse.** In the first version, u was appended to W and so entered
   the random features. That diluted the bandwidth and added spurious edges even with the oracle.
   **Fix:** `ctx` now enters the GCM and KCI regressions as linear columns next to the features, never inside them.
5. **The correction crashed with transforms.** RQ1's code ran the covariance correction on rotated and sheared
   proxies, where it is undefined and failed.
   **Fix:** the correction is skipped when `transform != none`.
6. **The spec's leave-one-out confounded-set test conditions on a collider.** It uses the full Markov
   blanket, so it flags the parents of confounded nodes.
   **Fix:** `confounded_set_loo_mode: pa_und`. Details and numbers in §6.3.
7. **Grid values did not override fixed values** in the sweep expansion. This blocked one-factor-at-a-time
   robustness blocks. Fixed in `expand_data_grid`; new `data.blocks` support.

### 1.2 Claims to restate in the paper

7. **RQ1 worlds:** d = 30, q = 3, children {2, 5, 15}, ER degree 2 for the N-curves (not "degree 0–2"). The degree
   {0, 1, 2} and k {5, 15} grid belongs to the protocol runs, at N ≤ 5k.
   The headline was verified: C-linked share 0.022 → 0.135 → 0.396 at R² = 0.95, k = 5.
8. **"LRpS+GES 0.90 vs 0.78" is wrong.** Those are LRpS+**PC** at 0.896 and the structured-noise method at 0.776,
   both *tuning* F1s on dev seeds, chosen with the truth.
   On evaluation seeds: LRpS+GES 0.941 / 0.918, against the main method's 0.892 / 0.905. LRpS is a strong baseline;
   do not present it as the weak one.
9. **The correction is not what the spec says.** There are two variants:
   - classical: a noisy oracle, so subtract Σ;
   - Berkson: a posterior mean, so add Σ.

   Own runs (d = 30, c = 10, N = 5000, u as context, 2 seeds):
   - **Degree 0:** LPO + posterior works. C-linked drops from about 106 to 3. The "F1 0.03" in the RQ1 report is a
     degree-0 artefact: there are no true edges, so F1 is meaningless.
   - **Degree 2:** LPO + posterior *raises* O-linked from about 7–10 to 48–63, and cuts C only modestly. LPO naive
     does nothing.
   - **In-sample xproj + correction:** F1 = 1.00 (Berkson exact).
   - **FA and PCA in-sample + correction:** partial, F1 about 0.35–0.49.

   Conclusion: the covariance correction does not need LPO. Its failures with FA and PCA come from
   misspecification. The core therefore has in-sample + correction rows, FA rows, and a degree-0 control
   (robustness block).
10. **RQ2 numbers:**
    - The RQ2 worlds use children {2, 5, 15}, pool d ∈ {10, 30}, and ran 1 model seed, not 3.
    - "LPO reaches naive" is slightly below it: 0.601–0.613 against 0.633.
    - The quoted R² range of 0.3–0.66 mixes two populations: xproj, an oracle-informed encoder (0.53–0.66), and the
      learnable encoders (0.31–0.41). Report them separately.
    - "1.4 O-links" is the naive-PC count; the learned LPO encoders give 3.7–5.0.
    - The MLP oracle at 0.733 / 0.923 is exact. "MLP" means a non-additive tanh network of width 16.
11. **`span_r2` is optimistic for pair-specific encoders.** It is computed on the pooled block. The new
    `span_r2_pair` averages R²(H | ẑ_ij) over sampled pairs, and Δ_ref uses it. For encoders that are not
    pair-specific, it equals `span_r2`.
12. **Transfer (B01, G01):**
    - The B01 GCM gain holds, but it was paired per masked dataset. Pair it per **source graph** instead (`world_id`
      = `<bench>/g<id>`).
    - After masking, B01 has 18–19 observed variables and G01 has 8–9.
    - G01's R² is quoted as 0.4–0.55; the code gives 0.35–0.38.
13. **RQ3 used its own generator.** Its settings:
    - c = 4 and unit noise;
    - 4 environments, seen by the encoder on training rows only;
    - a constant u in the PC data;
    - the encoder fitted in-sample and applied to test rows, with R² ≈ 0.37;
    - d ∈ {10, 30} and N ∈ {300, 1200}.

    What was confirmed and what was not:
    - Confirmed: the shear transform (z₁ += 0.5(z₀² − 1)), with Jaccard 0.381–0.552.
    - The KCI "about 90% less" result rests on d = 10, N = 300, ER + layered graphs only. That is the "40-world
      pilot".
    - GCM was never run.
    - Flips were never split by pair class. This branch adds that split (`flips_T/C/O`).
    - Alignment explains few flips (confirmed).
    - The seed-vs-seed Jaccard of 0.23–0.38 is driven by leakage.
    - The 19 Dec "fixed recovery" results (48 new hub/modular worlds, 4 children per cause, linear) show the
      posterior-variance correction *below* PC on X: F1 0.682 / 0.679 against 0.733 / 0.723 at N = 300 / 1200.
      The imposed in-sample iVAE reaches 0.350 / 0.348; latents as candidate nodes reach 0.485 / 0.541.
    - **Most relevant result for the common ground:** at *fixed* R²(H | ẑ), the coupling between X and the residual
      of ẑ decides the skeleton. Re-orienting that residual at random, which leaves every R² unchanged to 1e-14,
      raises F1 from 0.350 to 0.831 (paired +0.481, CI [0.453, 0.509], 48/48 worlds). Scaling the coupling by t
      flips the gain over PC on X between t = 0.5 (+0.12) and t = 0.75 (−0.035).
      Consequence: R² cannot be the only axis. This is the reason for Δ_ref against the *noisy oracle*, whose
      noise is independent of X given H: it is RQ3's "external" control.
    - Since 20 Dec, this RQ3 work is also isolated on `experiments/rq3` (d4f9abc, `rq3/`). It is extracted from
      `experiments/paul` (af49b05, e87e916, 8fa8159) with no new experiments.

    The RQ3 graph families (tiered, hub, modular, with Paul's weights) and the shear and monotone transforms are
    ported into the shared package.

### 1.3 Open rigor risks (not fixed; state them as limitations)

- **GCM regressions:** the RFF ridge is fitted in-sample, with no sample splitting. Its p-values can be anti-conservative.
- **LRpS hyperparameters:** retuned on development seeds of the common generator (§6.5).
- **DeCAMFounder** is not implemented: `run_baseline` raises `NotImplementedError`.
- **CAM-UV** needs `pygam`, now a dependency of the package. It takes minutes per run at d = 30.
- **G01 orientation:** the convention check warns that graphs g23, g37, g42 and g50 look more consistent with the
  transposed graph. They are kept as published; check them before quoting G01 results.
- **Known script bug:** `scripts/rq1x2/rq1x2_ivae.sbatch` references a config that does not exist (typo
  `rq1x2_ivaeeaire_complet.yaml`). It is left as is on this branch.
- **Ports to consider from RQ1:** null-pair calibration and the spectral-gap diagnostic.

---

## 2. What the branch adds

| file | content |
|------|---------|
| `synthetic/graphs.py` | graph families `tiered`, `hub`, `modular` (RQ3 weights). Each draws exactly round(deg·d/2) edges, then permutes labels |
| `proxy/generator.py` | `n_eval` (nested N), `world_id`, `id_dict` (backward-compatible ids), `n_used` |
| `proxy/encoders.py` | transforms `shear` and `monotone` (strength `ProxySpec.strength`, default 0.5) |
| `proxy/citests.py` | linear `ctx` in GCM/KCI; KCI with `approx=True` and a choosable kernel width (`kci_width`) |
| `proxy/learners.py` | `ContextCIT` (causal-learn plug-in, registered as `cg_context`); u as context and JCI tiers in `nodes_learner`; `output`/`marks` on `LearnerResult` |
| `proxy/scoring.py` | all common-ground scores (§3) |
| `proxy/baselines.py` | FCI, JCI-FCI, GES, LRpS+GES, LRpS+PC, CAM-UV, R²-SortnRegress; DeCAMFounder is a stub |
| `proxy/transfer.py` | loader for the masked real-graph benchmarks |
| `proxy/common_analysis.py` | world averaging, naive pairing, cluster bootstrap, Δ_ref, Table 1/2, stability |
| `proxy/metrics.py` | `span_r2_pair` |
| `proxy/sweep.py` | `common_ground: true` (adds the §3 columns), baselines, skip rules, `data.blocks`, `data.benchmarks` |
| `benchmarks/`, `scripts/prepare_benchmarks.py` | ported unchanged from `experiments/marcos` |
| `configs/common_ground/` | the core, robustness, cross-fit, KCI, transfer and pilot configs (§4) |
| `scripts/common_ground/` | `run_by_seed.py` (local runner), `check_core.py` (check and cost projection), `tune_lrps.py` |
| `tests/test_common_ground.py` | 26 tests (§5) |

`causal-learn >= 0.1.4` is now required, for `register_ci_test`.

---

## 3. Scoring reference (`scoring.py`, columns written when `common_ground: true`)

### 3.1 Target and pair classes

The target is **G\*[X]**, the DAG over the observed variables. Every unordered pair {i, j} falls in one class:

- **T**: an edge of G\*[X];
- **C**: not adjacent, but sharing a hidden parent;
- **O**: every other pair.

**O_u ⊂ O** holds the pairs of children of *different* confounders. Those pairs are dependent only through u, and
they are the pairs that test whether "u as context" works.

### 3.2 Skeleton by output type

How each output type is read when building the skeleton:

| output | learners | edge if |
|--------|----------|---------|
| `cpdag` | pc_always, pc_nodes, ges, lrps_*, r2sort | any mark between i and j |
| `pag` | fci, jci_fci, fci_nodes | any mark **except `<->`**; `_strict`: also not `o-o` |
| `camuv` | camuv | a directed edge (bidirected = confounded, not an edge) |

For `pc_nodes`, edges that causal-learn marks `<->` between observed variables are dropped as well (`xx_skeleton`).
The causal-learn endpoint convention was checked against the true directions: `G[a, b]` is the mark at a, with
TAIL = −1, ARROW = 1, CIRCLE = 2.

Columns:

- `skel_tp/fp/fn/precision/recall/f1/n_edges`;
- `T_missed`, `T_recall`;
- `C_linked`, `C_linked_share`, `O_linked`, `O_linked_share`, `Ou_linked`, `Ou_linked_share`;
- `n_pairs_T/C/O/Ou`;
- the same with the suffix `_strict` for PAGs.

### 3.3 Orientation

Orientation is scored for oriented outputs and for PAGs, against CPDAG(G\*[X]) (`dag_to_cpdag`).

- `n_common_adj`;
- `ahp` and `ahr`: arrowhead precision and recall on the adjacencies both graphs share;
- `cpdag_shd`, for CPDAGs only.

### 3.4 Confounded set

`cset_size`, `cset_precision`, `cset_recall`, `cset_f1` score the estimated set of observed variables that have a
hidden parent. The estimate comes from:

- FCI `<->` nodes;
- CAM-UV bidirected pairs;
- PC footprints;
- with `confounded_set_loo: true`, the leave-one-out test (`loo_confounded_set`): for each latent, the variable's
  dependence on ẑ given its CPDAG Markov blanket, with Bonferroni correction.

### 3.5 Other columns

- **Stability** (`common_analysis.stability`): Jaccard distance between skeletons, with flips split by class
  (`flips_T/C/O`). It compares native against `shear` and `rotate`, and seed against seed.
- **Descriptors:** `desc_r2_sortability` (CausalDisco style), `world_id`, `n_used`, `output`, `n_test_rows`.

---

## 4. Configs and how to run

All runs use `PYTHONPATH=src python scripts/proxy_sweep.py --config <cfg> --out <dir> --workers <n>`.

| config | jobs | what |
|--------|------|------|
| `core.yaml` | 21 240 (360 datasets) | mechanism {linear, mlp} × c {4, 10, 18} × N {1k, 5k, 20k nested} × 20 seeds; all proxies (incl. FA), 3 model seeds, every learner, Fisher-z + GCM, corrections none/naive/posterior |
| `robustness.yaml` | 2 940 (140 datasets) | one factor at a time around c = 10, N = 5000: graph families, degree 1/3, u role B/D |
| `robustness_k.yaml` | 220 | k = q − 1 and q + 2 |
| `crossfit.yaml` | 840 | negative control: row cross-fitting (PCA, iVAE), N = 5000 |
| `kci_slice.yaml` | 660 | KCI, median kernel width, N = 1000, 10 seeds |
| `transfer.yaml` | 5 076 (188 datasets: 54 B01, 134 G01) | B01 and G01 with the root masked. Run `scripts/prepare_benchmarks.py --ids B01 G01 --mask-k 1 2 --max-sets 3` first (5 MB download) |
| `pilots/*.yaml` | 40–320 each | the four decision pilots of the spec (§6) |

**Everything runs locally**; no cluster is needed (install: `docs/INSTALL.md` or the user guide). For long synthetic
sweeps use `scripts/common_ground/run_by_seed.py --config <cfg> --seeds 0-4 --workers 8`, which finishes one data seed
before the next. Sweeps resume, so a re-run skips finished jobs. `core.yaml` is frozen (§6.6).

**Interruptions and checkpoints.** Nothing finished is lost when a run stops:

- **Jobs:** each finished job writes `parts/<job_id>.csv` and `adj/<job_id>.npz` atomically, and a re-run skips it.
- **Learner runs:** inside a job, each finished learner run (one learner × test × α × u × correction) is
  checkpointed to `ckpt/<job_id>/`, atomically. A job stopped after hours resumes at its first unfinished
  learner run. The checkpoint folder is deleted once the job's part is written.
- **Progress log:** `progress.log` gets a timestamped line when each learner run starts, ends or reuses a
  checkpoint. The sweep's console lines are timestamped too.

The smallest unit that can still be lost is a single learner call, for example one FCI run, because
causal-learn cannot be checkpointed inside a call. Bound those with `discovery.timeout` or skip rules.
Skip rules can now also match on `hidden_children` and `n_observed`.

**Analysis** (`cei_ivae.proxy.common_analysis`):

```python
from cei_ivae.proxy import analysis as A, common_analysis as CA
runs = A.load_runs("results/common_ground/core")
w = CA.add_delta_ref(CA.add_naive_pairing(CA.world_average(runs)))
CA.paired_summary(w, by=["mechanism", "hidden_children", "n_used"])   # world-bootstrap CIs, won / lost shares
CA.table1(w, n=5000); CA.table2(w)
CA.stability("results/common_ground/core", runs)
```

How the analysis works:

- **CI-test policy** (`ci_test_policy`): Fisher-z in the linear and benchmark columns, GCM in the MLP columns.
  It is applied at analysis time, so the sweep runs both tests.
- **Naive pairing:** the naive reference is kind `none` with `pc_always`, run with the policy test at α = 0.01.
- **Δ_ref:** the distance to the noisy-oracle curve, interpolated on `span_r2_pair` and anchored at naive for
  R² = 0. `ref_between_anchor` flags interpolation below the first noisy-oracle point.

---

## 5. Tests

`pytest -q tests` runs 71 tests (26 of them new). The new tests cover:

- nested N and id backward compatibility;
- the graph families;
- shear, and the invariance of Fisher-z to rotation;
- the PAG rules;
- `dag_to_cpdag`;
- the pair classes, including the perfect score of the truth CPDAG;
- Jaccard and flips;
- `ContextCIT` against `CITester`, and linear ctx in GCM;
- the node learners with context;
- all baselines;
- the fast KCI against causal-learn;
- the frozen core config, and the warning when a folder mixes two protocols;
- the leave-one-out confounded set with the oracle, and its conditioning modes;
- skip rules and data blocks;
- checkpoint resume inside a job, and checkpoint clean-up;
- the benchmark loader;
- an end-to-end common-ground sweep and its analysis.

---

## 6. Pilots

The four decision pilots of the spec (§7.3) are in `configs/common_ground/pilots/`. They were run locally on
21 Dec 2026. Summary tables are in `docs/common_ground_pilots/`; the raw parts are in
`results/common_ground/pilots/` (gitignored). All rows are linear unless stated otherwise, with d = 30, q = 3,
ER degree 2, N = 5000 (the nested prefix of N = 20 000), u with 10 levels, α = 0.01 and Fisher-z.

### 6.1 Pilot 2: u as context (complete: 60 jobs, 10 worlds × {linear, MLP}, c = 10)

Paired effect of giving u to `pc_always`, as world-mean ΔF1 (min to max):

| mechanism | test | none | oracle | noisy oracle (R² 0.9) |
|-----------|------|------|--------|------------------------|
| linear | Fisher-z | +0.000 (−0.006, +0.013) | −0.002 (−0.015, 0) | +0.002 (−0.007, +0.010) |
| linear | GCM | +0.000 (−0.006, +0.004) | −0.003 (−0.026, 0) | +0.003 (−0.008, +0.016) |
| MLP | Fisher-z | −0.003 (−0.019, +0.005) | +0.010 (−0.024, +0.062) | +0.006 (−0.007, +0.030) |
| MLP | GCM | +0.004 (−0.004, +0.016) | −0.004 (−0.028, 0) | +0.004 (0, +0.015) |

The O_u pairs (88.6 per world) are almost never linked, even *without* u: at most 1.2 per world. Variance-only
modulation through u does not produce detectable spurious edges in these worlds, so the spec's argument for u
(it removes O_u links) has nothing to act on.

**Decision:** keep u in every learner (core default). It is neutral, costs nothing under GCM, and is required for
roles B and D. Do not claim a u benefit for the primary worlds; the robustness block (u role B) is where u
matters.

**Side result:** in the MLP worlds, the oracle reaches F1 0.668 with Fisher-z against 0.908 with GCM. This
supports the analysis-time CI-test policy (GCM in the MLP columns).

### 6.2 Pilot 3: pervasive cell (complete: 40 jobs, 10 worlds, c = 18)

| method | skel F1 | C-linked share | O-linked share | s / world |
|--------|---------|----------------|----------------|-----------|
| oracle + PC (`pc_always`) | 0.984 | 0.002 | 0.001 | 0.1 |
| LRpS + GES | **0.957** | 0.002 | 0.002 | 0.5 |
| LRpS + PC | **0.954** | 0.002 | 0.002 | 0.2 |
| naive PC | 0.308 | 0.334 | 0.004 | 5 |
| PCA removal + PC (pca in-sample, `pc_always`) | 0.243 | 0.375 | 0.223 | 9 |
| … + posterior correction | 0.465 | 0.164 | 0.126 | 2 |
| FA in-sample + PC | 0.236 | 0.370 | 0.189 | 9 |
| … + posterior correction | 0.469 | 0.167 | 0.114 | 2 |
| GES (no proxy) | 0.202 | 0.676 | 0.181 | 4200 |

**Decision:** the generator is not the problem. LRpS approaches the oracle in the pervasive cell, as the
low-rank-plus-sparse model predicts.

"PCA removal + PC" (here, partial correlations given the in-sample PC scores, which is algebraically
X(I − V_k V_kᵀ)) does **not** approach the oracle. It falls *below* naive, even though PCA recovers H with
R² = 0.82. The in-sample block contains X_i and X_j, so the O-linked share goes from 0.004 to 0.22 (mechanism M2).
d = 30 is far from the d ≫ k regime in which PCA removal is consistent.

This makes LRpS the strong no-proxy baseline of Table 1, and the PCA-removal row a leakage illustration.
GES alone costs about 70 minutes per world at d = 30, N = 5000, which bounds the core's budget.

### 6.3 Pilot 4: confounded set (stopped at 112 of 120 jobs; complete except FCI-type rows at c = 18)

**Coverage.** Every `pc_always` row (naive, oracle, noisy oracle, PCA LPO) covers all 10 worlds at c = 4, 10
and 18. FCI and JCI-FCI cover 10 / 10 / **2** worlds. The 8 missing c = 18 jobs are the no-proxy jobs. Their
naive-PC rows were checkpointed before the stop, and `docs/common_ground_pilots/confounded_set.csv` includes
them (`from_checkpoint`).

**Run history:**
- **First run:** stopped on 21 Dec after 25 h. Three no-proxy c = 18 jobs had each run more than 12.5 h inside
  plain FCI, with no checkpoints at that time.
- **Resume:** with per-learner checkpoints and the skip rule `{learner: fci, hidden_children: 18}`. JCI-FCI
  returns the same confounded sets.
- **Final stop:** 22 Dec. None of the 8 remaining JCI-FCI runs at c = 18 had finished after 5.6 h each, on
  8 workers. In the 2 worlds that did finish, JCI-FCI took 1.5 h on average and 2.2 h at most.

Mean confounded-set F1 over 10 worlds; FCI and JCI-FCI at c = 18 over 2 worlds. The flag-all column is the score
of the trivial estimator that flags every variable: 0.518 / 0.831 / 0.969 at c = 4 / 10 / 18 (true set size
10.5 / 21.4 / 28.2 of 30).

| c | LOO, oracle, `mb` (spec) | LOO, oracle, `pa_und` | LOO, noisy oracle (R² 0.9), `pa_und` | LOO, PCA LPO, `pa_und` | FCI | JCI-FCI | flag all |
|---|---|---|---|---|---|---|---|
| 4 | 0.768 | **0.879** | 0.889 | 0.608 | 0.727 | 0.727 | 0.518 |
| 10 | 0.913 | **0.963** | 0.952 | 0.900 | 0.940 | 0.942 | 0.831 |
| 18 | 0.986 | **0.995** | 0.983 | 0.979 | 0.981 (2) | 0.981 (2) | 0.969 |

Skeletons of the same runs (`pc_always`, skel F1): naive 0.792 / 0.476 / 0.308, oracle 0.975 / 0.988 / 0.984,
PCA LPO 0.763 / 0.439 / 0.313 at c = 4 / 10 / 18.

Findings:

1. **The spec's leave-one-out construction has a collider bug.** It conditions on the full Markov blanket, which
   includes children. A child that has a hidden parent is a collider (X_j → X_c ← H), so conditioning on it makes
   X_j dependent on H. With the oracle, 39 of 42 false positives are *parents* of confounded nodes; recall is 1
   throughout.
   **Fix:** `confounded_set_loo_mode: pa_und` conditions on parents and undirected neighbours only. It is now an
   option of `loo_confounded_set` and the sweep; the default stays `mb` (the spec) for reproducibility.
   `scripts/rescore_confounded_set.py` recomputes every mode from the saved graphs. Its `mb` mode reproduced the
   sweep's own values exactly on the 94 jobs checked.
2. **The target is degenerate at c ≥ 10.** Flagging everything already scores 0.83 and 0.97. The spec's
   criterion "oracle F1 > 0.9" is therefore informative only at c = 4. There the oracle reaches 0.88 with
   `pa_und` (just below the bar) and 0.77 with the spec's `mb`. The learned proxy (PCA LPO) reaches 0.61, only
   0.09 above flag-all.
3. **FCI and JCI-FCI** give identical sets. Their sets are worse than the oracle LOO test at every c, and their
   skeletons collapse as c grows: lenient skel F1 0.74 → 0.40 → 0.17, T-recall 0.72 → 0.38 → 0.14. Under
   pervasive confounding they mark most true edges `<->`.
4. **FCI cost at d = 30, N = 5000** (mean / max per world):

   | | c = 4 | c = 10 | c = 18 |
   |---|---|---|---|
   | FCI | 20 s / 62 s | 53 min / 3.5 h | 3.7 h / 5.7 h (2 worlds); > 12.5 h in 3 others, unfinished |
   | JCI-FCI | 6 s / 22 s | 16 min / 1.1 h | 1.5 h / 2.2 h (2 worlds); > 5.6 h in 8 others, unfinished |

   The 2 worlds that finished are the easy ones, so the c = 18 means understate the cost.

**Decisions for the core sweep:**
- **The confounded set is a secondary diagnostic, not a validated estimator.** Even the oracle misses the spec's
  0.9 bar where the target is informative.
- **Report it with `pa_und`, next to the flag-all reference, in the c = 4 column only.** Show c ≥ 10 for
  completeness, marked as degenerate.
- **FCI-type learners are not feasible in the pervasive cells.** `core.yaml` asks for `fci`, `jci_fci` and
  `fci_nodes` at c = 18 and N up to 20 000. Under its current skip rules, FCI-type learners run in every c = 18 world
  with Fisher-z at every N, including N = 20 000, and with GCM at N ≤ 5000.
  **Decided 22 Dec:** `core.yaml` now restricts FCI, JCI-FCI and FCI-nodes to c ∈ {4, 10}, with the skip rule
  `{learner: [fci, jci_fci, fci_nodes], hidden_children: 18}`. Report "did not finish in the time budget" as a
  result for the pervasive cells.

### 6.4 Pilot 1: GCM stability (complete: 320 jobs, 40 worlds)

d = 10, c = 4, N = 1000, linear, 20 ER and 20 tiered worlds. Jaccard distance between the skeletons obtained with ẑ
and with sheared ẑ (lower is more stable), averaged over worlds. The difference is paired by world, with a bootstrap
95% CI.

| proxy | Fisher-z | GCM | KCI | GCM − KCI |
|-------|----------|-----|-----|-----------|
| oracle | 0.193 | 0.008 | 0.007 | +0.001 (−0.011, +0.013) |
| iVAE leave-pair-out | 0.060 | 0.009 | 0.021 | −0.013 (−0.026, 0.000) |
| iVAE in-sample | 0.537 | 0.096 | 0.040 | +0.056 (+0.030, +0.081) |
| PCA in-sample | 0.532 | 0.103 | 0.026 | +0.077 (+0.053, +0.102) |

- **Decision:** GCM is within 0.1 of KCI for every proxy, so by the pilot's rule **GCM is the single nonlinear test**.
  `kci_slice.yaml` stays as an optional check.
- **Limit:** with in-sample (leaky) proxies GCM is still less stable than KCI, clearly so, and for PCA the CI just
  passes 0.1. The rule holds comfortably only for the oracle and leave-pair-out proxies.
- **Stable is not correct:** the in-sample proxies stay at F1 0.35–0.39 with all three tests.
- **Cost:** GCM takes 2–8 s per run here, KCI 27–134 s.
- **KCI code:** `kci_pvalue` now computes the gamma approximation from traces, without eigendecompositions, and caches
  its matrices. It matches causal-learn (largest p-value difference 5e-4 over 27 tests at n = 1000, no decision
  changed at α = 0.01). Without this the pilot could not run on a laptop.

Table: `docs/common_ground_pilots/gcm_stability.csv`.

### 6.5 LRpS penalties, tuned on development worlds

`scripts/common_ground/tune_lrps.py`, data seeds 1000–1009 (never scored), linear, c ∈ {4, 10, 18} × N ∈ {1k, 5k, 20k}.
A 5 × 5 grid and 9 finer pairs were ranked with LRpS+PC; the best four and RQ1's pair were confirmed with LRpS+GES.

| (α, β) | mean F1 (LRpS+GES) | worst cell |
|--------|--------------------|------------|
| **(0.015, 0.03)** | **0.903** | **0.815** |
| (0.0075, 0.01) | 0.902 | 0.798 |
| (0.02, 0.05), RQ1 | 0.900 | 0.788 |
| (0.01, 0.02) | 0.897 | 0.767 |

The core now uses (0.015, 0.03). The gain over RQ1's pair is within noise (+0.003 ± 0.003), so earlier LRpS results
stay valid. Table: `docs/common_ground_pilots/tune_lrps.csv`.

### 6.6 Core: frozen, checked, not run

- **Frozen:** `core.lock` holds the digest of `core.yaml`, and a test fails if a setting changes.
- **Checked:** `check_core.py` ran every cell at N = 1000 on development seed 1000, each learner run capped at 60 s:
  150 jobs, no failures, every learner called. CAM-UV hit the cap in all 6 runs, so it was checked separately (135 s
  at d = 30, N = 1000).
- **Not run:** N = 1000 alone needs at least **178 CPU-hours** (about 22 h on 8 workers). This is a lower bound:
  capped runs count 60 s. N = 5000 and 20 000 come on top and are not projected.
- **Open choice:** the frozen core has no time limit per learner run. The most expensive learners in the check were
  FCI-nodes and PC-nodes with GCM (about half of their runs hit the cap).
