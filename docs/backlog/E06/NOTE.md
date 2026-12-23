# E06: null simulations at c = 6 and 18

**Answer.**
1. Yes, the bias is the predicted one: -0.200 and +0.167 at c = 6 (theory -1/5, +1/6), -0.059 and +0.056 at c = 18 (theory
   -1/17, +1/18). The exact posterior and PCA agree with the theory to 0.0002 or better.
2. Yes, the uncorrected test is calibrated: its statistic has standard deviation 0.96 to 1.01. It aims well at a wrong target.
3. The two matching corrections hit the right target (|bias| at most 0.002) but are no longer calibrated tests at small c: for a
   nominal 1 %, full + variance rejects 0.2-0.3 % and pair withheld + calibrated 4.2-4.8 % at c = 6; 0.6-0.7 % and 1.5-1.6 % at c = 18.

36 jobs (6 cells x 6 seeds, 2300-2305), 200 fresh samples each, 0 failures, 13 min on 8 workers. Commit run: `f2c4cf2` (code
and configs identical to `9ae4df0`). Config unmodified.

| Pure children, no correction | theory | exact, N = 1,000 / 5,000 | PCA, N = 1,000 / 5,000 | sd of the statistic |
|---|---|---|---|---|
| c = 6, full input | -0.2000 | -0.2001 / -0.2000 | -0.2002 / -0.2000 | 0.96 to 1.01 |
| c = 6, pair withheld | +0.1667 | +0.1667 / +0.1667 | +0.1668 / +0.1667 | 0.99 to 1.01 |
| c = 18, full input | -0.0588 | -0.0588 / -0.0588 | -0.0589 / -0.0588 | 1.00 |
| c = 18, pair withheld | +0.0556 | +0.0556 / +0.0556 | +0.0556 / +0.0556 | 1.00 |

## Against `READING_RULE.md` (fixed before the run)

- **B1, bias: met** in all 8 cells x proxies.
- **B2, calibration without correction: met** in all 8.
- **B3, usable corrected tests (|bias| < 0.005, rejection 0.5-2 %): met at c = 18, not at c = 6.** The bias part always holds,
  the rejection part fails. On 22 Dec, c = 10 failed it too (0.4-0.5 % and 2.2-2.3 %).
- **B4, worlds with X-X edges, exact posterior, N = 5,000.** Full + variance: met at c = 4 (0.62 %), missed by a hair at
  c = 18 (0.499 % for a bar of 0.5 %: read it as conservative, not as a failure). Pair withheld + calibrated: **not met**, 25 % and 41 % of
  the true nulls rejected at c = 4 and 18. This is the wrong target of Prop. 4, as on 22 Dec at c = 10 (48 %).

## Added after reading the tables (`spread.py`)

The corrected test measures its noise with the corrected covariance, whereas the sampling noise is roughly that of the
uncorrected one. This suggests a standard deviation of about 1 - 1/c (full + variance) and c/(c-1) (calibrated). Measured
against guessed: 0.83-0.87 / 0.83, 0.89-0.91 / 0.90, 0.94-0.95 / 0.94 and 1.26-1.30 / 1.20, 1.12-1.14 / 1.11, 1.06-1.07 / 1.06 at
c = 6, 10, 18. Good at c = 10 and 18, too small for the calibrated rule at c = 6. An approximation, not a proof. It does not shrink with N.

## What to change in the paper

- Fig. 2 can be drawn at c = 6, 10, 18. For c = 10 use the 22 Dec worlds.
- `docs/SIGNED_COUPLING.md`, Section 4, point 3 says the corrected tests are "slightly off". That is true at c = 10, not at
  c = 6, where the calibrated rule rejects four to five times too often. Say that the corrections fix the target, not the calibration.
- The adjusted test does not become valid with more data at fixed c; it does with more children.

## Limits

- **The 6 pure-child worlds are not 6 different worlds.** `pure_child_world` gives every child the same loading up to its sign, so
  they differ by signs and random draws only. The intervals across them are simulation noise; they say nothing about unequal
  loadings. The formulas are stated for equal loadings.
- Two proxies only (exact, PCA). The config has no neural encoder (`reps_neural: 0`).
- Linear worlds. In the sparse worlds N = 5,000 only, and PCA stays far from valid even with its matching correction (38-56 % rejections).

## Files

`null.csv`: official table (|bias| only). `signed_bias.py`: `signed_bias.csv` (signed bias, theory, intervals, rules B1-B4),
`worlds.csv`, `signed_bias_22dec_c10.csv` (same reading of the 22 Dec worlds). `spread.py`: `spread.csv`.
