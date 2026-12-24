# E12: imperfect proxy without leakage (noise independent of X)

**Answer.**
1. At fixed quality R², the share of confounded pairs linked by mistake grows with N: from 4% to 45% between N = 1,000 and 20,000 at R² = 0.9 and c = 10. True in 60 of 60 worlds for each R² from 0.5 to 0.95.
2. Without leakage, pairs with no shared confounder stay at the level of the true H (R² >= 0.95).
3. The closed form has the right shape but overshoots: we observe what it predicts with 3.4 times fewer rows (median for R² >= 0.9, from 1.8 to 6.4).

2,100 runs (60 worlds, 5 sizes, 7 proxies), no failure, commit `9ae4df0`, official configuration unchanged.

Run with a faster version of the Fisher-z test (`docs/backlog/E05/rapide.py`). Check: 260 runs redone with the official code, 119 columns compared, no difference.

## Criteria set before the run

- Z1, growth with N for R² from 0.8 to 0.99: **met** from 0.8 to 0.95 (60 of 60 worlds), **barely visible** at 0.99 (35 of 60, 1.4% at most).
- Z2, formula right within a factor 2 on N: **not met** (median 3.4 for R² >= 0.9, much more for R² <= 0.8).
- Z3, O links at the level of the true H: **met** for R² >= 0.95; small excess at R² = 0.5 and c = 10 (+0.9 link [0.5 ; 1.4] at N = 20,000).

## Files

- `E12_report.pdf`: one-page report.
- `resume.csv`: table of `proxy_summary.py` by c, N and proxy.
- `observe_prevu.csv`: observed share, predicted share with N then N/4 rows, and the factor between the two.
