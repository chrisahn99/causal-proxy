# E08a: regime table, linear worlds, c = 4

**Answer.**
1. LRpS + GES leads the column at every N: F1 0.89 / 0.86 / 0.81 at N = 1,000 / 5,000 / 20,000 (PC without proxy 0.81 / 0.79 / 0.77).
2. No learned proxy is clearly better than PC without proxy, at any N, with or without correction. As trained, all 8 are worse from N = 5,000 on.
3. No correction is promoted.

20 worlds (seeds 0-19) x 3 N x 10 proxies = 600 jobs, 2,100 rows, 0 failures, 0 timeouts. Commit run: `21a3202` (code and configs
identical to `9ae4df0`). Config unmodified. 3 h 12 min on 8 workers, not 1 h: see "Time" below.

F1 (mean of 20 worlds). "Full" = the encoder sees all variables, "hidden" = the tested pair is withheld:

| Method | N = 1,000 | N = 5,000 | N = 20,000 |
|---|---|---|---|
| PC given the true H (reference) | 0.97 | 0.98 | 0.98 |
| LRpS + GES | 0.89 | 0.86 | 0.81 |
| PC, no proxy | 0.81 | 0.79 | 0.77 |
| iVAE full, as trained | 0.41 | 0.40 | 0.38 |
| iVAE full + variance | 0.72 | 0.58 | 0.48 |
| iVAE hidden, as trained | 0.79 | 0.75 | 0.73 |
| iVAE hidden, calibrated | 0.62 | 0.60 | 0.54 |
| iVAE hidden, half | 0.81 | 0.78 | 0.76 |

All methods with intervals: `regime.csv`. The paper table: `../E08_report/table3_linear.csv`.

## Against `READING_RULE.md` (fixed before the run)

- **R1, as trained against no proxy:** 23 of 24 proxy x N cells hurt, 1 is unclear (FA hidden, N = 1,000).
- **R2, leader:** LRpS + GES, clearly, at the three N. Gap to the runner-up +0.07 [0.05, 0.10], +0.07 [0.05, 0.10], +0.04 [0.02, 0.07].
- **R3, promotion:** none of the 20 learned proxy x correction pairs, at any N.
- **R4, more data:** F1 *falls* from N = 1,000 to 20,000 for LRpS + GES (-0.08 [-0.10, -0.05]), PC (-0.04) and every learned proxy
  (clearly for all but iVAE and VAE full, as trained). It does not fall for PC given H (+0.01 [0.00, 0.02]).
- **Sanity:** PC given H is the best row, as it should be.

## Worth knowing

- **The proxies are poor here.** R2(H | proxy) is 0.21 to 0.27, against 0.57 to 0.69 at c = 10 and 0.74 to 0.84 at c = 18.
- **There is little to gain.** Only 16 of 435 pairs are confounded without being linked. PC without proxy draws 14 false links at
  N = 5,000; PCA full draws 82, of which 75 between pairs with no common hidden cause.
- **LRpS + GES also degrades with N** (2.4 -> 12.0 false links). Do not present it as solved at c = 4.
- **PCA full and PCA hidden have the same R2 (0.27) and F1 0.24 against 0.75** at N = 5,000. Their leakage differs (0.13 against
  0.06), so this illustrates "equal recovery, different graphs", not the sign of the coupling.

## Limits

- Linear worlds, ER graphs of degree 2, d = 30, q = 3, Fisher-z, alpha = 0.01. One training seed per neural encoder.
- LRpS penalties were tuned on worlds of the same generator (seeds 1000-1009), and these worlds match its assumptions. Its lead is
  a statement about linear worlds.
- The three N of a world are nested; E08a, b and c share the seeds 0-19.
- Intervals are not corrected for the many comparisons.

## Time

90 % of the job time went to FA with the pair hidden: it refits FA for each of the 435 pairs, and at c = 4 a fit can need hundreds of
iterations (up to 677 in a sample of 48 fits, about 8 at c = 18). None of the sampled fits reached the limit of 1,000.

## Files

`summary.csv`: official table (`proxy_summary.py`). `columns.py` (used by the three tasks): `regime.csv` (means, intervals),
`against.csv` (R1, R3), `leaders.csv` (R2), `more_data.csv` (R4). In the tables `naive` = "+ variance", `posterior` = "calibrated".
For full input the two are identical (checked), so only `naive` is kept in our tables.
Check: 96 jobs over the three tasks (seeds 4 and 13, N = 1,000 and 5,000, all proxies except FA hidden and the true H) rerun from
scratch, encoders retrained: identical.
