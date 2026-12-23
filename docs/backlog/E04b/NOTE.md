# E04b: corrections across c and N, second half of the seeds

**Answer.**
1. On single tests, yes: with the exact posterior each correction keeps its pattern in all 9 cells. Variance repairs full input
   down to the level of the true H, and moves the pair-withheld tests further from 0.
2. On graphs, "wrong for the other input" depends on c. With the exact posterior, variance hurts pair-withheld graphs at c = 10 and 18 for
   N = 1,000 and 5,000 (+14 to +35 false links) and *helps* them at c = 4, N = 20,000 (-6.5). The calibrated rule hurts at c = 4
   and 10. At c = 18 it lowers the false links of the learned proxies on average (-9 to -33), clearly for FA, not clearly for iVAE.
3. One learned combination passes the promotion rule in one cell (iVAE, full + variance, c = 18, N = 1,000). Do not use it as a
   remedy: see below.

54 jobs (6 seeds 2266-2271 x 3 c x 3 N), 0 failures, 33 min on 8 workers. Commit run: `f2c4cf2` (code and configs identical to
`9ae4df0`). Config unmodified. Read on its own, with the rule fixed before E04a and E04b started.

False links per graph, exact posterior (mean of 6 worlds):

| c | N | full: none | full: + variance | hidden: none | hidden: + variance | hidden: calibrated | true H |
|---|---|---|---|---|---|---|---|
| 4 | 1,000 | 11.3 | 0.2 | 11.7 | 10.7 | 46.3 | 0.5 |
| 4 | 5,000 | 13.8 | 0.3 | 17.3 | 14.8 | 63.5 | 0.3 |
| 4 | 20,000 | 18.2 | 0.5 | 25.2 | 18.7 | 76.8 | 0.3 |
| 10 | 1,000 | 36.3 | 0.3 | 26.3 | 42.5 | 53.8 | 0.5 |
| 10 | 5,000 | 64.5 | 0.3 | 63.0 | 77.0 | 121.0 | 0.5 |
| 10 | 20,000 | 77.2 | 0.3 | 93.3 | 97.5 | 178.0 | 0.7 |
| 18 | 1,000 | 47.7 | 0.3 | 35.0 | 66.8 | 35.3 | 1.0 |
| 18 | 5,000 | 112.5 | 0.2 | 114.8 | 150.0 | 115.7 | 0.3 |
| 18 | 20,000 | 148.2 | 1.0 | 182.8 | 196.7 | 197.8 | 0.7 |

## Against `READING_RULE.md` (fixed before the run)

| Rule | exact | FA | iVAE | PCA |
|---|---|---|---|---|
| P1, variance lowers false links, full input | 9/9 | 8/9 | 9/9 | 9/9 |
| P2, variance raises \|rho\| of confounded pairs, pair withheld | 9/9 | 7/9 | 7/9 | 9/9 |
| same, on false links (reported next to P2) | 4/9 | 5/9 | 4/9 | 6/9 |
| P3, calibration adds O-links, pair withheld | 9/9 | 9/9 | 9/9 | 9/9 |

- **P1** fails for FA at c = 4, N = 20,000 (-2.7 [-10.7, 4.7], 3 of 6 worlds).
- **P2** fails for FA and iVAE at c = 4, N = 5,000 and 20,000 (changes of +0.002 to +0.004).
- **P3** holds in all 36 cells x proxies. It speaks of O-links only (see point 2 for the total).
- **P4, exact + variance against the true H: met in 9 of 9** (at most 1 false link per graph).
- **P4, promotion: 1 cell.** iVAE full + variance at c = 18, N = 1,000: F1 0.80 against 0.85 for LRpS + GES, difference -0.05
  [-0.13, 0.02]. The rule only asks that the interval reaches 0, and with 6 worlds it is wide. Many combinations were tried
  (21 learned ones in each of 9 cells). The same combination is not promoted at N = 5,000 or 20,000, where it trails LRpS by 0.41 and
  0.58. E04a does not promote it in this cell (-0.12 [-0.19, -0.04]), nor do the 12 pooled worlds (-0.09 [-0.14, -0.03]).

F1 of a learned proxy with its matching correction:

| c | N | iVAE full + variance | no proxy | LRpS + GES |
|---|---|---|---|---|
| 4 | 1,000 | 0.73 | 0.83 | 0.91 |
| 4 | 5,000 | 0.56 | 0.81 | 0.88 |
| 4 | 20,000 | 0.47 | 0.80 | 0.82 |
| 10 | 1,000 | 0.72 | 0.56 | 0.91 |
| 10 | 5,000 | 0.51 | 0.47 | 0.94 |
| 10 | 20,000 | 0.38 | 0.44 | 0.89 |
| 18 | 1,000 | 0.80 | 0.37 | 0.85 |
| 18 | 5,000 | 0.53 | 0.31 | 0.95 |
| 18 | 20,000 | 0.35 | 0.28 | 0.93 |

Against no proxy, iVAE + variance is better at c = 18 (all N) and at c = 10, N = 1,000; it is worse at c = 4 (all N) and, slightly, at c = 10,
N = 20,000. Its gain over the uncorrected proxy shrinks with N in every c.

## Limits

- 6 worlds per cell: intervals are coarse, and a cell that fails or passes alone proves little.
- Linear worlds, X-X degree 2, d = 30, q = 3, Fisher-z. Neural encoders trained once per world.
- "Exact" uses the true parameters: an identification result, not a method.
- The three N of a world are nested (same graph and parameters), so the 9 cells are 18 worlds, not 54 independent ones.
- The `draw` arm depends on the machine (see the E05 note). It is not used in any statement here.

## Files

`c*_n*/corrections.csv`, `remedies.csv`: official tables. From `../E04a/patterns.py E04b`: `differences.csv`, `rules.csv`, `enough.csv`.
Check: 4 jobs (seeds 2267 and 2270, c = 4 and 10, N = 1,000) rerun from scratch, encoders retrained, give identical tables.
