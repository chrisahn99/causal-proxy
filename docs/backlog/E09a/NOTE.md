# E09a: regime table, nonlinear worlds, c = 4

**Answer.**
1. No learned proxy improves on PC without proxy (F1 0.79 under GCM). With the pair hidden, all four tie with it (0.79).
2. With full input, all four are clearly worse, in 20 of 20 worlds: F1 0.28 (PCA) to 0.54 (FA).
3. GCM changes little here (+0.01 for PC). PC given H reaches 0.90, against 0.86 with Fisher-z.

20 worlds (seeds 0-19) x 10 proxies = 200 jobs, x 2 tests = 400 rows, 0 failures, 0 timeouts. Commit run: `178146d` (code and
configs identical to `common-ground`). Config unmodified. 9 min on 8 workers.

F1, mean of 20 worlds, N = 1,000. "Full" = the encoder sees all variables, "hidden" = the tested pair is withheld:

| Method | GCM (the column) | Fisher-z (reference) |
|---|---|---|
| PC given the true H (reference) | 0.90 | 0.86 |
| PC, no proxy | 0.79 | 0.78 |
| PCA / FA / VAE / iVAE, hidden | 0.79 / 0.79 / 0.79 / 0.79 | 0.77 / 0.77 / 0.77 / 0.78 |
| PCA / FA / VAE / iVAE, full | 0.28 / 0.54 / 0.43 / 0.43 | 0.26 / 0.54 / 0.42 / 0.43 |

All methods with intervals: `regime.csv`. The paper table: `../E09_report/table3_nonlinear.csv`.

## Against `READING_RULE.md` (fixed before the run)

- **R1, as trained against no proxy (GCM):** full input hurts for 4 of 4 encoders (-0.25 to -0.52). Hidden is unclear for 4 of 4: the
  differences are -0.007 to 0.000, and every interval lies within [-0.023, +0.010]. Fisher-z gives the same verdicts.
- **R2, leader (among the methods run):** PC without proxy, not clearly (gap to iVAE hidden 0.000 [-0.010, 0.010]). Five methods are tied.
- **R3, hiding the pair:** helps for 4 of 4 encoders, +0.24 (FA) to +0.52 (PCA).
- **R4, GCM against Fisher-z:** small. +0.04 [0.03, 0.05] for PC given H, +0.01 for PC, 0.00 to +0.02 for the learned proxies.
- **Sanity:** PC given H is the best row under both tests, as it should be.

## Worth knowing

- **The proxies are poor here:** R2(H | proxy) is 0.16 to 0.19.
- **There is little to gain:** only 16 of 435 pairs share a hidden cause without being linked; PC draws 7 false links there.
- **What full input breaks:** iVAE full draws 24 false links between pairs with no common hidden cause (PC: 0.5) and misses 13 true
  links instead of 5.
- **PCA full and PCA hidden recover H equally well (0.19) and score 0.28 against 0.79.** Their leakage differs (0.14 against 0.05), so this
  shows that recovery does not decide the graph. It does not isolate the sign of the coupling.

## Limits

- One mechanism (tanh networks), ER graphs of degree 2, d = 30, q = 3, N = 1,000 only, alpha = 0.01, one training seed per neural encoder.
- **No LRpS + GES row and no correction:** neither is in this config, so the column cannot say whether LRpS + GES still leads. It probably does:
  the RQ1 study (`origin/experiments/rq1`, `docs/rq1/resultats/protocole/principal_resume.csv`) has it at F1 0.80 (c = 5) and 0.78 (c = 15) in
  MLP worlds at N = 1,000, degree 2, on other seeds, penalties and F1 column (`proj_f1`). Read after our runs; indicative only.
- PCA and FA hide exactly the pair, VAE and iVAE hide blocks of variables. Do not rank encoders among the "hidden" rows.
- E09a, b and c share the seeds 0-19. Intervals are not corrected for the many comparisons.

## Files

`summary.csv`: official table (`proxy_summary.py`). `columns.py` (used by the three tasks): `regime.csv` (means, intervals),
`against.csv` (R1, R3), `leaders.csv` (R2), `test_effect.csv` (R4).
Checks: 60 jobs over the three tasks (seeds 4 and 13, all proxies) rerun from scratch, encoders retrained: identical. F1 and false
links of the 1,200 rows recomputed from the saved graphs without `scoring.py`: identical.
