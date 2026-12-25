# E09b: regime table, nonlinear worlds, c = 10

**Answer.**
1. With the pair hidden, learned proxies are slightly better than PC without proxy: F1 0.55 to 0.56 against 0.53 under GCM.
2. With full input, all four are clearly worse, in 20 of 20 worlds: 0.25 to 0.31.
3. Everything stays far from PC given the true H (0.87). The nonlinear test alone does not repair confounding (+0.02 for PC).

20 worlds (seeds 0-19) x 10 proxies = 200 jobs, x 2 tests = 400 rows, 0 failures, 0 timeouts. Commit run: `178146d` (code and
configs identical to `common-ground`). Config unmodified. 18 min on 8 workers.

F1, mean of 20 worlds, N = 1,000. "Full" = the encoder sees all variables, "hidden" = the tested pair is withheld:

| Method | GCM (the column) | Fisher-z (reference) |
|---|---|---|
| PC given the true H (reference) | 0.87 | 0.78 |
| PC, no proxy | 0.53 | 0.51 |
| PCA / FA / VAE / iVAE, hidden | 0.55 / 0.56 / 0.56 / 0.55 | 0.53 / 0.53 / 0.53 / 0.53 |
| PCA / FA / VAE / iVAE, full | 0.25 / 0.31 / 0.30 / 0.29 | 0.25 / 0.29 / 0.29 / 0.29 |

All methods with intervals: `regime.csv`. The paper table: `../E09_report/table3_nonlinear.csv`.

## Against `READING_RULE.md` (fixed before the run)

- **R1, as trained against no proxy (GCM):** hidden helps for 4 of 4 encoders, but by little: +0.02 to +0.03, lower bounds +0.004 to
  +0.011, better in 12 to 16 of 20 worlds. Full input hurts for 4 of 4 (-0.22 to -0.27). Fisher-z gives the same verdicts.
- **R2, leader (among the methods run):** FA hidden, not clearly (gap to VAE hidden +0.004 [-0.005, 0.014]). The four hidden proxies are tied.
- **R3, hiding the pair:** helps for 4 of 4 encoders, +0.25 to +0.30.
- **R4, GCM against Fisher-z:** +0.09 [0.07, 0.12] for PC given H, +0.02 for PC, 0.00 to +0.03 for the learned proxies.
- **Sanity:** PC given H is the best row under both tests, as it should be.

## Worth knowing

- **The gain of the hidden proxies is fragile.** It is small, the four comparisons are not independent, and it does not show in the
  SHD of the oriented graph (47 to 49, PC 47). Do not build a claim on this column alone.
- **PCA full and PCA hidden recover H almost equally (0.53, 0.52) and score 0.25 against 0.55.** Their leakage differs (0.07 against 0.02), so
  this shows that recovery does not decide the graph. It does not isolate the sign of the coupling.
- **GCM removes false links only when H is known:** PC given H has 0.4 confounded links under GCM and 6.8 under Fisher-z. PC without
  proxy still has 29 under GCM (32 under Fisher-z).

## Limits

Same as E09a: one mechanism, N = 1,000 only, one training seed per neural encoder, no LRpS + GES row (it would probably lead, see the E09a note) and no correction in the config,
hidden rows of PCA/FA and VAE/iVAE not comparable, intervals not corrected for the many comparisons.

## Files

`summary.csv`: official table (`proxy_summary.py`). `regime.csv`, `against.csv`, `leaders.csv`, `test_effect.csv`: from
`../E09a/columns.py E09b`. See the E09a note for the checks.
