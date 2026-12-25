# E15: negative control, cross-fitting over rows

**Answer.**
1. No, splitting rows does not remove the full-input bias. With 5 folds, 95 % (iVAE, c = 4) to 100 % of the false links stay, and
   the leftover correlation on fixed valid tests stays at 0.98 to 1.01 times its full-input value.
2. One bar was missed by a hair: iVAE at c = 4, ratio of false links 0.947 [0.896, 1.001] for a lower bound required above 0.90. So the
   pre-set criterion holds in 5 of 6 cells for false links (X1), and in 6 of 6 for the bias itself (X3).
3. That 5 % is real but does not come from holding rows out: five iVAEs that all saw every row, glued together in the same way, give at
   least the same drop (follow-up designed after the miss).

60 worlds (seeds 0-19 at c = 4, 10, 18), N = 5,000, 300 jobs, 0 failures, 5 min on 8 workers. Commit run: `7ab78aa` (code and configs
identical to `9ae4df0`). Config unmodified. Added checks: 96 jobs, 10 min; follow-up: 100 jobs, 5 min; 0 failures.

| | false links, full | split | ratio [95 % CI] | F1, split - full [95 % CI] | leftover, split / full [95 % CI] |
|---|---|---|---|---|---|
| PCA, c = 4 | 82.4 | 82.1 | 0.996 [0.991, 1.001] | +0.001 [-0.002, 0.002] | 0.997 [0.996, 0.999] |
| PCA, c = 10 | 104.5 | 104.3 | 0.998 [0.994, 1.001] | +0.002 [0.000, 0.003] | 0.999 [0.999, 0.999] |
| PCA, c = 18 | 135.4 | 135.3 | 1.000 [0.998, 1.001] | +0.000 [-0.000, 0.000] | 1.000 [1.000, 1.000] |
| iVAE, c = 4 | 52.9 | 50.1 | **0.947 [0.896, 1.001]** | +0.024 [0.005, 0.044] | 0.975 [0.922, 1.030] |
| iVAE, c = 10 | 87.8 | 87.2 | 0.993 [0.976, 1.009] | -0.002 [-0.009, 0.006] | 0.994 [0.971, 1.010] |
| iVAE, c = 18 | 124.7 | 124.6 | 0.999 [0.984, 1.016] | -0.004 [-0.009, 0.001] | 1.009 [1.006, 1.013] |

Leftover = mean |partial correlation| of non-adjacent pairs with a common confounder, one fixed valid test per pair (0 is right).

## Against `READING_RULE.md` (fixed before the run)

- **X1, false links stay: met in 5 of 6 cells**, missed for iVAE at c = 4.
- **X2, F1 within 0.05: met** in all 6.
- **X3, the bias stays: met** in all 6.
- **X4, the measure can see a change: met.** Withholding the pair raises the signed leftover in 20 of 20 worlds in every cell (+0.10 to
  +0.17). It changes the sign of the error at c = 10 and 18; it does not cure it.
- **X5, theory: met.** Pure children, PCA, split rows: -0.3333, -0.1111, -0.0588 for -1/(c-1) at c = 4, 10, 18. At N = 300 the gap to
  the theory is at most 0.0003.

## Follow-up on the missed bar (after the fact, c = 4 only, five new training seeds averaged per world)

| iVAE, c = 4 | false links | against full [95 % CI] |
|---|---|---|
| full | 52.6 | |
| split | 50.3 | -2.4 [-3.8, -1.0], ratio 0.955 [0.928, 0.980] |
| patchwork: five iVAEs trained on all rows, glued like split | 49.3 | -3.4 [-4.9, -1.8], ratio 0.936 [0.908, 0.964] |

It explains the miss, it does not cancel it. Holding rows out does lower the leftover by 2 % against the patchwork (0.980 [0.962, 0.997]).

## Do not write

- "Cross-fitting changes nothing" (iVAE, c = 4), or "all criteria were met".
- That the full-input leftover is negative everywhere: at c = 4 it is +0.07 (PCA) and +0.09 (iVAE), because the proxy recovers only a quarter
  of H there and mostly underpays. The -1/(c-1) is for good proxies in pure-child worlds.

## Limits

Linear worlds, N = 5,000, 5 folds, small iVAE (`fast` preset). A large network on few rows could overfit, a separate error that row
splitting might reduce; not tested. Seeds 0-19 are shared with E08 to E13 on purpose; no result of those tasks was read.

## Files

- `E15_report.pdf` (`.tex`, `build.sh`, `make_figures.py`, `figures/`): plain-language report.
- `summary.csv`: table of `proxy_summary.py`. `sweep_means.csv`, `worlds.csv`: same runs, means with standard errors, and per world.
- `rules.csv`: every rule and paired difference, by `tables.py`. `controls_means.csv`, `pure.csv`: added checks (`controls.py`).
- `followup.csv`: follow-up (`followup.py`).
