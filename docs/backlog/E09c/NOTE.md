# E09c: regime table, nonlinear worlds, c = 18

**Answer.**
1. This is where hiding the pair pays: under GCM the four hidden proxies reach F1 0.44 to 0.49 against 0.36 for PC without proxy, each better
   in 20 of 20 worlds.
2. With full input, learned proxies are worse than no proxy for PCA, FA and iVAE (0.31 to 0.33) and unclear for VAE (0.33).
3. All remain far from PC given the true H (0.84).

20 worlds (seeds 0-19) x 10 proxies = 200 jobs, x 2 tests = 400 rows, 0 failures, 0 timeouts. Commit run: `178146d` (code and
configs identical to `common-ground`). Config unmodified. 28 min on 8 workers.

F1, mean of 20 worlds, N = 1,000. "Full" = the encoder sees all variables, "hidden" = the tested pair is withheld:

| Method | GCM (the column) | Fisher-z (reference) |
|---|---|---|
| PC given the true H (reference) | 0.84 | 0.70 |
| PC, no proxy | 0.36 | 0.35 |
| PCA / FA / VAE / iVAE, hidden | 0.49 / 0.48 / 0.44 / 0.44 | 0.44 / 0.44 / 0.40 / 0.41 |
| PCA / FA / VAE / iVAE, full | 0.31 / 0.31 / 0.33 / 0.33 | 0.30 / 0.30 / 0.32 / 0.31 |

All methods with intervals: `regime.csv`. The paper table: `../E09_report/table3_nonlinear.csv`.

## Against `READING_RULE.md` (fixed before the run)

- **R1, as trained against no proxy (GCM):** hidden helps for 4 of 4 encoders, +0.08 (VAE, iVAE) to +0.12 (PCA, FA). Full input hurts for PCA, FA
  and iVAE (-0.04 to -0.06), unclear for VAE (-0.031 [-0.064, 0.001]). Under Fisher-z, VAE full just passes the bar for "hurts".
- **R2, leader (among the methods run):** PCA hidden, not clearly (gap to FA hidden +0.003 [-0.004, 0.010]).
- **R3, hiding the pair:** helps for 4 of 4 encoders, +0.11 to +0.18.
- **R4, GCM against Fisher-z:** +0.13 [0.11, 0.17] for PC given H, +0.03 to +0.05 for hidden proxies, +0.01 for PC, +0.02 at most for full input.
- **Sanity:** PC given H is the best row under both tests, as it should be.

## Worth knowing

- **Where the gain comes from:** PCA hidden draws 38 false links against 55 for PC, and misses 7 true links against 10.
- **It is a partial repair:** 38 false links remain for about 29 true ones. PC given H draws 1.
- **PCA full and PCA hidden recover H almost equally (0.69, 0.68) and score 0.31 against 0.49.** Their leakage differs (0.040 against 0.011), so
  this shows that recovery does not decide the graph. It does not isolate the sign of the coupling.

## Limits

Same as E09a: one mechanism, N = 1,000 only, one training seed per neural encoder, no LRpS + GES row (it would probably lead, see the E09a note) and no correction in the config,
intervals not corrected for the many comparisons. PCA and FA beat VAE and iVAE among the hidden rows, but they hide exactly the pair while
the networks hide whole blocks: the gap may come from the hiding scheme, not from the encoder. In the linear column (E08c) the gain
of the hidden proxies was gone at N = 5,000 or more; nothing here says it would survive with more data.

## Files

`summary.csv`: official table (`proxy_summary.py`). `regime.csv`, `against.csv`, `leaders.csv`, `test_effect.csv`: from
`../E09a/columns.py E09c`. See the E09a note for the checks.
