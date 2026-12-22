# Signed coupling: the experiment that decides the reframing

Question: *why do equally accurate confounder proxies yield different causal graphs?* Proposed answer: recovery
R²(H | ẑ) and squared leakage do not say in which **direction** the error of the proxy co-varies with X, and that sign
moves CI decisions. This file holds the protocol (written before the fresh worlds were run), the commands, and the
results. Source of the design: *IJCAI proxy review*, Sections 4 and 6 (its Section 5 is deliberately not used).

## 1. Decision rule, fixed before the fresh runs

Written on 22 Dec 2026 after a plumbing pilot on seeds 2000–2001 and before any run on seeds 2100–2111. It is an
internal protocol, not an external registration. The review states the rule in words; the numbers below are ours.
Unit = world (graph and parameters); the nested N of a world are averaged first. Intervals are 95 % world bootstraps.

**Lead with the mechanism** if D0, D1 and D2 hold:

- **D0, the intervention is clean.** Largest violation of the moment identities (Gram matrix, design cross-products,
  R², leakage of every pair) below 1e-8.
- **D1, reflection changes fixed queries.** On the frozen oracle bank, the share of decisions that differ between ẑ and
  its reflection has a lower bound above 5 %, for each of PCA, VAE and iVAE with full input. LPO blocks are held to the
  same bar separately: failing it restricts the claim to full-input proxies.
- **D2, the initial divergence predicts edge errors.**
  - (a) Among pairs whose S = ∅ decision differs between the two arms, the share that ends with the predicted edge
    difference (edge only in the arm that rejected) is at least 1.5 times the share of that difference among all pairs
    (lower bound of the ratio above 1.5).
  - (b) On non-adjacent pairs, |partial correlation| at the frozen query predicts the native proxy's false links
    better with the signed term than without it (paired difference in AUC, lower bound above 0), and better than the
    squared leakage of the pair.

**Promote a remedy** only if, in the sparse cell and with a *learned* encoder, it lowers false links (C + O) against the
same encoder's mean, loses at most 0.02 of T-recall, and is not below tuned LRpS in skeleton F1. A gain limited to the
exact posterior is an identification result under assumptions.

**Restrict to linear adjustment** if, in MLP worlds, the second measurement raises F1 under Fisher-z but not under GCM
(gain net of the change of naive PC, lower bound above 0).



## 2. Commands

```bash
for s in signed corrections null second_view swap; do
  PYTHONPATH=src python scripts/signed_study.py --config configs/signed_coupling/$s.yaml --out results/signed/$s --workers 8
done
PYTHONPATH=src python scripts/signed_report.py  --root results/signed --out docs/signed_coupling
PYTHONPATH=src python scripts/signed_figures.py --root results/signed --out docs/signed_coupling/figures
PYTHONPATH=src python scripts/signed_population_lpo.py          # exact population check of the calibrated rule
```

About 55 minutes in total on 9 workers of a 10-core laptop for the first four, and about 40 minutes for `swap`. Runs resume: launch the same command again. Raw parts are in
`results/signed/` (gitignored); tables and figures are in `docs/signed_coupling/`.

## 3. Verdict (22 Dec 2026, 148 jobs, no failure)

**The rule of Section 1 is not met in full: D0, D1 and D2b hold, D2a fails.** The sign of the coupling changes tests
and graphs, but the first flipped test does not predict which edge ends up wrong. The reframing is supported at the
level of a *query*, and by intervention at the level of a *graph*. The paper must not claim that the first flipped test
predicts the final edge. A follow-up designed after this failure (Section 6) shows that edge changes do come from the
pair's own tests.

| Rule | Result | Met? |
|---|---|---|
| D0 moments | largest error 2e-14 | yes |
| D1 fixed queries, full input | decisions changed: PCA 29 %, VAE 26 %, iVAE 25 % (lower bounds 27, 24, 23) | yes |
| D1 fixed queries, LPO | PCA 18 %, VAE 14 %, iVAE 14 % (lower bounds 16, 12, 12); at c = 4 VAE and iVAE are at 5 %, not above the bar | yes, pooled |
| D2a first divergence | ratio 1.06 / 1.08 / 0.95 (iVAE / VAE / PCA, full), 0.68 / 0.59 / 0.74 (LPO); bar 1.5 | **no** |
| D2b signed term | AUC gain over the unsigned terms +0.22 to +0.24 (full), +0.03 to +0.04 (LPO); over squared leakage +0.28 to +0.56 | yes |
| Remedy | no learned encoder × correction is promoted; best is iVAE full + variance, F1 0.50 against 0.94 for LRpS + GES | none |
| Validity | in MLP worlds the second measurement helps full-input proxies under GCM (+0.35 to +0.36) as under Fisher-z (+0.32 to +0.34) | no restriction to linear adjustment |

**Reading of D2a.** The rule compares "the predicted edge difference" with "that difference among all pairs"; the code,
written before the results were read, counts a difference in either direction in the denominator. If one reads the
denominator as differences in one direction only (half of them), the full-input ratios are 1.9 to 2.2 and pass, and the
LPO ratios are 1.2 to 1.5 (lower bounds 1.05 to 1.35) and still fail. We keep the stricter reading. Compared with pairs
that did *not* diverge at S = ∅, the ratio is 0.9 to 1.1 (full) and 0.5 to 0.65 (LPO): no signal.

**Why it fails.** 64 to 75 % of the final edge differences start with a different *query* (another edge was removed
earlier), not with another decision on the same query. An early flip is usually undone by a later separating set. Section 6
tests whether the search is therefore responsible for the change; it is not.

## 4. What else the runs show

1. **Graphs.** Reflection raises F1 by 0.15 to 0.21, in 35 or 36 of 36 worlds, for full input and LPO alike. With zero
   coupling, full-input proxies are above naive PC (0.65 vs 0.545); as trained they are at 0.28 to 0.36.
2. **The reflected proxy does not test better.** Wrong decisions on the frozen bank go from 36.1 to 36.7 % (iVAE full)
   and from 28.4 to 31.2 % (iVAE LPO) while F1 rises. Never present the reflection as an improvement of the tests.
3. **The bias is the predicted one.** Null simulations at c = 10: −0.111 (full, theory −1/9), +0.100 (LPO, theory +1/10).
   The statistic has standard deviation 0.99 to 1.00: wrong target, not wrong calibration. The corrected tests are
   slightly off: variance addition 0.90 (conservative), calibrated 1.12 (2.2 % rejections at α = 1 %).
4. **Corrections.** Without X–X edges, variance repairs full input and worsens LPO (|ρ| 0.10 → 0.17), and calibration
   repairs LPO. With X–X edges, full input + variance is exact for the exact posterior (F1 0.985, PC given H 0.984), but
   calibration makes LPO worse even with exact parameters (O-links 10 → 55).
5. **The 22 Dec audit is explained by the calibrated rule, not by variance addition.** O-links under PCA LPO: mean 8,
   + variance 3, calibrated 55. The briefing attributes the 8 → 55 jump to variance addition; the audited option
   `correction: posterior` is the calibrated rule.
6. **Mechanism of that failure** (`scripts/signed_population_lpo.py`, 40 worlds, no sampling): the rule is exact when the
   pair has no X–X neighbour or when the whole components of the pair are withheld. Otherwise it multiplies the remaining
   leak by V M⁻¹.
7. **Second measurement.** Reflection moves F1 by +0.17 to +0.22 when the proxy tests its own data, and by −0.04 to
   +0.02 when it tests the second measurement: with the coupling gone, the sign no longer matters. For LPO in MLP worlds
   the gain of the second measurement is not distinguishable from 0.

## 5. Limits

- 12 seeds per cell (8 for the second measurement), d = 30, q = 3, u role A. The 36 worlds of D1/D2 are 12 seeds × 3
  values of c. A repeat on new seeds is task E01 of `docs/BACKLOG.md`.
- D2b decomposes the partial correlation on the data the search used. It is not an out-of-sample prediction.
- The numeric thresholds are ours, written on the day of the run.
- Reflection, zero coupling, the exact posterior and the departure of cross-moments all use the true H.
- Neural encoders: one model seed per world.
- Earlier evidence: Paul's RQ3 mirror study of 19 Dec (`origin/experiments/rq3`) already ran the reflection on 80
  latents, full input only. F1 at N = 300: PCA 0.286 → 0.657, VAE 0.362 → 0.662, iVAE 0.357 → 0.668. This study adds LPO,
  zero coupling, the frozen bank, the trace and the corrections.

## 6. Follow-up after D2a failed: the pair's own tests, or the search?

Written on 22 Dec 2026 at 20:36, **after** D2a failed and after one smoke world (seed 2340, now excluded) suggested the
answer; before any run on seeds 2341–2351. This is a follow-up hypothesis. It does not replace D2a, which stays failed.

Study `swap`: for up to 15 pairs of each class per world, PC is run with the proxy reflected (i) for everyone, (ii) for the
tests of this pair only, (iii) for all other pairs only. **Criterion:** among the sampled pairs whose edge changes under
(i), the share that also changes under (ii) exceeds the share that also changes under (iii), lower bound of the paired
world difference above 0, for each proxy.

**Result (22 jobs, 11 worlds, N = 1000 and 5000; table `swap_reproduced.csv`). Criterion met for every proxy.**

| Proxy | changed pairs | reproduced by the pair's own reflection | by everyone else's | difference [95 % CI] |
|---|---|---|---|---|
| PCA, full | 288 | 96 % | 7 % | +0.89 [0.86, 0.93] |
| iVAE, full | 249 | 96 % | 7 % | +0.89 [0.85, 0.92] |
| iVAE, LPO | 125 | 94 % | 4 % | +0.91 [0.85, 0.95] |

So edge changes come from the pair's own tests, not from the search around it. This also corrects the reading of D2a:
"the first divergence is a different query" does not mean that the search caused the change. PC runs many tests per pair,
and any of them can remove the edge; the first one that differs is rarely the one that decides.

What the paper may say: *reversing the sign in one pair's own tests is enough to change that pair's edge.* What it may not
say: *the first flipped test predicts the final edge.* Limits: centre cell only (c = 10), linear worlds, 15 pairs per
class and world; c = 4 and 18 are task E16.
