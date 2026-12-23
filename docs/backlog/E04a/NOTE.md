# E04a: corrections across c and N, first half of the seeds

**Answer.**
1. On single tests, yes: with the exact posterior each correction keeps its pattern in all 9 cells. Variance repairs full input
   down to the level of the true H, and moves the pair-withheld tests further from 0.
2. On graphs, only half of it: "variance repairs full input" holds everywhere, but "wrong for the other input" depends on c.
   Variance hurts pair-withheld graphs at c = 18 (+30 false links at N = 1,000 and 5,000) and *helps* them at c = 4, N = 20,000 (-7.5). The
   calibrated rule hurts at c = 4 and 10, and lowers the false links of the learned proxies at c = 18 (-14 to -44).
3. No learned proxy with a correction is promoted in any cell. LRpS + GES leads everywhere.

54 jobs (6 seeds 2260-2265 x 3 c x 3 N), 0 failures, 34 min on 8 workers. Commit run: `f2c4cf2` (code and configs identical to
`9ae4df0`). Config unmodified.

False links per graph, exact posterior (mean of 6 worlds):

| c | N | full: none | full: + variance | hidden: none | hidden: + variance | hidden: calibrated | true H |
|---|---|---|---|---|---|---|---|
| 4 | 1,000 | 13.3 | 0.5 | 12.7 | 13.2 | 51.7 | 0.8 |
| 4 | 5,000 | 14.8 | 0.3 | 18.2 | 16.3 | 71.8 | 0.5 |
| 4 | 20,000 | 18.3 | 0.3 | 26.3 | 18.8 | 92.8 | 0.5 |
| 10 | 1,000 | 36.0 | 0.5 | 26.2 | 37.3 | 57.3 | 0.5 |
| 10 | 5,000 | 59.0 | 0.5 | 60.0 | 66.7 | 121.2 | 0.5 |
| 10 | 20,000 | 67.5 | 0.0 | 89.3 | 84.5 | 166.8 | 0.0 |
| 18 | 1,000 | 45.5 | 0.7 | 37.2 | 67.3 | 32.7 | 1.2 |
| 18 | 5,000 | 102.3 | 0.7 | 118.7 | 148.5 | 108.0 | 1.2 |
| 18 | 20,000 | 137.0 | 0.5 | 188.8 | 194.0 | 183.8 | 1.0 |

## Against `READING_RULE.md` (fixed before the run)

| Rule | exact | FA | iVAE | PCA |
|---|---|---|---|---|
| P1, variance lowers false links, full input | 9/9 | 8/9 | 9/9 | 9/9 |
| P2, variance raises \|rho\| of confounded pairs, pair withheld | 9/9 | 6/9 | 6/9 | 6/9 |
| same, on false links (reported next to P2) | 3/9 | 4/9 | 2/9 | 4/9 |
| P3, calibration adds O-links, pair withheld | 9/9 | 9/9 | 9/9 | 9/9 |

- **P1** fails for FA at c = 10, N = 20,000 (-6.5 [-15.7, 1.3], 4 of 6 worlds).
- **P2** fails for the learned proxies in the three cells c = 4: the change is there but tiny (+0.003 to +0.013).
- **P3** holds in all 36 cells x proxies. It speaks of O-links only. At c = 18 the learned proxies lose more C-links than they
  gain O-links, so the total goes down (last sentence of point 2) and F1 goes up by 0.03 to 0.11.
- **P4, exact + variance against the true H: met in 9 of 9** (at most 0.67 false link per graph). **Promotion: none.**

F1 of a learned proxy with its matching correction:

| c | N | iVAE full + variance | no proxy | LRpS + GES |
|---|---|---|---|---|
| 4 | 1,000 | 0.75 | 0.80 | 0.89 |
| 4 | 5,000 | 0.59 | 0.79 | 0.88 |
| 4 | 20,000 | 0.51 | 0.78 | 0.84 |
| 10 | 1,000 | 0.71 | 0.59 | 0.91 |
| 10 | 5,000 | 0.50 | 0.51 | 0.93 |
| 10 | 20,000 | 0.35 | 0.48 | 0.90 |
| 18 | 1,000 | 0.77 | 0.37 | 0.89 |
| 18 | 5,000 | 0.54 | 0.30 | 0.95 |
| 18 | 20,000 | 0.36 | 0.28 | 0.93 |

Against no proxy, iVAE + variance is better at c = 18 (all N) and at c = 10, N = 1,000; it is worse at c = 4 (all N) and at c = 10,
N = 20,000. Its gain over the uncorrected proxy shrinks with N in every c.

## What to change in the paper

- `docs/SIGNED_COUPLING.md`, Section 4, point 4 comes from c = 10 only. "Variance worsens LPO" is true of single tests everywhere, not of
  graphs. "Calibration makes LPO worse" is true of O-links everywhere, not of the graph at c = 18.
- Why, as far as the C / O split shows: variance makes every payment smaller. It leaves more confounded pairs linked (C up) and
  also shrinks the leak (O down). At c = 4 few pairs are confounded, so the second effect wins once N is large.

## Limits

- 6 worlds per cell: intervals are coarse, and a cell that fails or passes alone proves little.
- Linear worlds, X-X degree 2, d = 30, q = 3, Fisher-z. Neural encoders trained once per world.
- "Exact" uses the true parameters: an identification result, not a method.
- The three N of a world are nested (same graph and parameters), so the 9 cells are 18 worlds, not 54 independent ones.
- The `draw` arm depends on the machine (see the E05 note). It is not used in any statement here.

## Files

`c*_n*/corrections.csv`, `remedies.csv`: official tables. `patterns.py` (used by E04b too): `differences.csv` (correction minus
none, paired), `rules.csv` (P1-P3), `enough.csv` (P4, comparisons with the true H, LRpS and no proxy).
Check: 4 jobs (seeds 2261 and 2264, c = 4 and 18, N = 1,000) rerun from scratch, encoders retrained, give identical tables.
