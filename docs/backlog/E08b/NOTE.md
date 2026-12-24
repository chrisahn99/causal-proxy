# E08b: regime table, linear worlds, c = 10

**Answer.**
1. LRpS + GES leads the column by far at every N: F1 0.91 / 0.93 / 0.90 at N = 1,000 / 5,000 / 20,000 (PC without proxy 0.55 / 0.46 / 0.43).
2. Learned proxies beat PC without proxy only at N = 1,000, and mostly after a correction (best: iVAE full + variance, 0.72). At N = 5,000
   none is clearly better; at N = 20,000 all 28 rows are clearly worse.
3. No correction is promoted.

20 worlds (seeds 0-19) x 3 N x 10 proxies = 600 jobs, 2,100 rows, 0 failures, 0 timeouts. Commit run: `21a3202` (code and configs
identical to `9ae4df0`). Config unmodified. 1 h 02 min on 8 workers.

F1 (mean of 20 worlds). "Full" = the encoder sees all variables, "hidden" = the tested pair is withheld:

| Method | N = 1,000 | N = 5,000 | N = 20,000 |
|---|---|---|---|
| PC given the true H (reference) | 0.97 | 0.98 | 0.98 |
| LRpS + GES | 0.91 | 0.93 | 0.90 |
| PC, no proxy | 0.55 | 0.46 | 0.43 |
| iVAE full, as trained | 0.38 | 0.31 | 0.27 |
| iVAE full + variance | 0.72 | 0.48 | 0.35 |
| iVAE hidden, as trained | 0.56 | 0.44 | 0.39 |
| iVAE hidden, calibrated | 0.48 | 0.38 | 0.33 |
| iVAE hidden, half | 0.54 | 0.45 | 0.41 |

All methods with intervals: `regime.csv`. The paper table: `../E08_report/table3_linear.csv`.

## Against `READING_RULE.md` (fixed before the run)

- **R1, as trained against no proxy:** full input hurts in all 12 proxy x N cells. Hidden: at N = 1,000, FA and PCA help (+0.02 to +0.03),
  VAE and iVAE are unclear; all four hurt at N = 5,000 and 20,000.
- **R2, leader:** LRpS + GES, clearly, at the three N. Gap to the runner-up +0.19 [0.15, 0.23], +0.46 [0.43, 0.48], +0.47 [0.44, 0.50].
- **R3, promotion:** none of the 20 pairs, at any N. The closest trails LRpS + GES by 0.19 (iVAE full + variance, N = 1,000).
- **R4, more data:** F1 falls clearly from N = 1,000 to 20,000 for PC (-0.12) and every learned proxy (-0.10 to -0.37). No clear change for
  LRpS + GES (-0.01 [-0.03, 0.02]); PC given H gains 0.01.
- **Sanity:** PC given H is the best row, as it should be.

## Worth knowing

- **Variance always helps full input, never enough.** iVAE full: +0.34, +0.17, +0.08 F1 against no correction. The gain shrinks with N.
- **The calibrated rule trades one error for another:** iVAE hidden at N = 5,000, C-links 63 -> 48 but O-links 6 -> 38.
- Same pattern as E04a and E04b (other seeds): there, iVAE full + variance gave 0.71-0.72 / 0.50-0.51 / 0.35-0.38.

## Limits

Same as E08a: linear worlds only, one training seed per neural encoder, nested N, LRpS tuned on worlds of the same generator, intervals
not corrected for the many comparisons.

## Files

`summary.csv`: official table (`proxy_summary.py`). `regime.csv`, `against.csv`, `leaders.csv`, `more_data.csv`: from
`../E08a/columns.py E08b`. See the E08a note for the names and the reproducibility check.
