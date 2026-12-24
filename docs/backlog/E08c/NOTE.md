# E08c: regime table, linear worlds, c = 18

**Answer.**
1. LRpS + GES leads the column at every N: F1 0.88 / 0.94 / 0.92 at N = 1,000 / 5,000 / 20,000 (PC without proxy 0.38 / 0.30 / 0.28).
2. This is where learned proxies help most: full input + variance beats PC without proxy at every N, for all 4 proxies. The best (iVAE)
   goes 0.79 / 0.50 / 0.33, so most of the gain is lost as N grows.
3. No correction is promoted. The closest, iVAE full + variance at N = 1,000, still trails LRpS + GES by 0.09 [0.06, 0.12].

20 worlds (seeds 0-19) x 3 N x 10 proxies = 600 jobs, 2,100 rows, 0 failures, 0 timeouts. Commit run: `21a3202` (code and configs
identical to `9ae4df0`). Config unmodified. 1 h 10 min on 8 workers.

F1 (mean of 20 worlds). "Full" = the encoder sees all variables, "hidden" = the tested pair is withheld:

| Method | N = 1,000 | N = 5,000 | N = 20,000 |
|---|---|---|---|
| PC given the true H (reference) | 0.97 | 0.98 | 0.98 |
| LRpS + GES | 0.88 | 0.94 | 0.92 |
| PC, no proxy | 0.38 | 0.30 | 0.28 |
| iVAE full, as trained | 0.39 | 0.26 | 0.22 |
| iVAE full + variance | 0.79 | 0.50 | 0.33 |
| iVAE hidden, as trained | 0.48 | 0.31 | 0.25 |
| iVAE hidden, calibrated | 0.51 | 0.35 | 0.27 |
| iVAE hidden, half | 0.38 | 0.28 | 0.26 |

All methods with intervals: `regime.csv`. The paper table: `../E08_report/table3_linear.csv`.

## Against `READING_RULE.md` (fixed before the run)

- **R1, as trained against no proxy:** hidden input helps at N = 1,000 (4 of 4 proxies), is unclear at 5,000 and hurts at 20,000. Full input
  is unclear at N = 1,000 (FA hurts) and hurts at 5,000 and 20,000.
- **R2, leader:** LRpS + GES, clearly, at the three N. Gap to the runner-up (iVAE full + variance) +0.09 [0.06, 0.12], +0.44 [0.41, 0.47],
  +0.59 [0.57, 0.62].
- **R3, promotion:** none of the 20 pairs, at any N. In particular the pair that passed in one cell of E04b (iVAE full + variance, c = 18,
  N = 1,000, 6 worlds) fails here with 20 other worlds, which supports the E04b reading: a lucky pass.
- **R4, more data:** F1 falls clearly for PC (-0.11) and every learned proxy (-0.12 to -0.47). It rises for LRpS + GES (+0.04 [0.02, 0.06]) and
  PC given H (+0.02).
- **Sanity:** PC given H is the best row, as it should be.

## Worth knowing

- **Good recovery is not enough.** iVAE full reaches R2(H | proxy) = 0.84 at N = 5,000 and draws 125 false links, more than no proxy (100).
- **Variance is wrong for hidden input here:** iVAE, N = 5,000, 124 -> 141 false links. The calibrated rule lowers them (124 -> 102).

## Limits

Same as E08a: linear worlds only, one training seed per neural encoder, nested N, LRpS tuned on worlds of the same generator, intervals
not corrected for the many comparisons.

## Files

`summary.csv`: official table (`proxy_summary.py`). `regime.csv`, `against.csv`, `leaders.csv`, `more_data.csv`: from
`../E08a/columns.py E08c`. See the E08a note for the names and the reproducibility check.
