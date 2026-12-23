# E01: repeat of the reflection study on new seeds

**Answer.**
1. The 22 Dec result holds on 20 unseen worlds: D0, D1 and D2b are met for all six proxies, with values close to 22 Dec.
2. Mirroring the error raises F1 by 0.17 to 0.22 on average, in 20 of 20 worlds for every proxy, at both N.
3. D2a fails again, more clearly: ratios 0.52 to 0.82 for a bar of 1.5. The first flipped test does not predict the wrong edge.

20 worlds (seeds 2200-2219, c = 10, N = 1,000 and 5,000 nested), 40 jobs, 0 failures, 11 min on 8 workers. Commit run:
`9ae4df0`. Config unmodified.

| Rule | E01 (20 worlds) | 22 Dec, same cell (c = 10, 12 worlds) | Met? |
|---|---|---|---|
| D0 | largest error 2e-14 | same order | yes |
| D1, full input | PCA 30 %, VAE 29 %, iVAE 27 % (lower bounds 28, 27, 26) | 29, 27, 25 % | yes |
| D1, LPO | PCA 21 %, VAE 16 %, iVAE 16 % (lower bounds 19, 15, 15) | 18, 14, 14 % | yes |
| D2a, full input | 0.77 / 0.82 / 0.78 (PCA / VAE / iVAE) | 0.94 / 1.04 / 1.00 | **no** |
| D2a, LPO | 0.68 / 0.52 / 0.59 | 0.82 / 0.66 / 0.75 | **no** |
| D2b, against unsigned | +0.23 to +0.27 (full), +0.02 to +0.04 (LPO) | +0.23 to +0.26, +0.02 to +0.03 | yes |
| D2b, against leakage | +0.28 to +0.58 | +0.26 to +0.55 | yes |

The verdict of 22 Dec pools c = 4, 10, 18; E01 has c = 10 only. Compare with `verdict_vs_22dec.csv`, not with
`docs/signed_coupling/verdict.csv`.

## Two sentences of `docs/SIGNED_COUPLING.md` to correct

- **The lenient reading of D2a no longer rescues full input.** Section 3 says that, with a one-direction denominator (ratios
  doubled), full input passes. Here the doubled ratios are 1.53 to 1.63 with lower bounds 1.40 to 1.49: below 1.5.
- **"The reflected proxy does not test better" (Section 4, point 2) depends on c.** With full input at c = 10, mirroring
  *lowers* the share of wrong decisions on the frozen bank, by 3 to 6 points here and in the 22 Dec worlds
  (`bank_error.csv`). The 22 Dec data show the same at c = 4 and the opposite at c = 18 (+10 to +13 points); pooling hid it.
  With LPO at c = 10 it raises it, by 2 to 4 points. Mirroring still needs the true H, so it is still not a method.

## Limits

One cell (c = 10, linear, d = 30), one training seed per encoder and world. Says nothing new about c = 4 or 18.

## Files

Official tables of `signed_report.py`: `verdict`, `bank_flips`, `error_prediction`, `f1_change`, `graphs`,
`initial_divergence`, `moments`, `replay_flips`. Added by `compare.py`: `verdict_vs_22dec`, `worlds`, `by_n`, `bank_error`.
Check: 4 jobs (seeds 2203 and 2211) rerun from scratch, encoders retrained, give identical tables.
