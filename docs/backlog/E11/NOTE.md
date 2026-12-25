# E11: CAM-UV baseline, nonlinear worlds

**Answer.**
1. CAM-UV does not solve the problem. Skeleton F1 at N = 1,000: 0.74 / 0.53 / 0.40 at c = 4 / 10 / 18, falling clearly at each step.
2. It is about as good as PC without proxy: below it at c = 4 (-0.05), not distinguishable at c = 10 and 18. PC given the true H is at 0.83 to 0.89.
3. Its "hidden cause here" marks are mostly right at c = 18 (92 % on such pairs) but far too rare: 20 of the 296 pairs concerned.

10 worlds (seeds 0-9) x 3 c = 30 jobs, 30 rows, 0 failures, 0 timeouts. Commit run: `d69e0d4`. Config unmodified. 31 min on 8 workers
(the backlog said 10).

F1, mean and 95 % interval over 10 worlds, N = 1,000:

| Method | c = 4 | c = 10 | c = 18 |
|---|---|---|---|
| **CAM-UV** | 0.74 [0.72, 0.76] | 0.53 [0.48, 0.57] | 0.40 [0.36, 0.43] |
| CAM-UV, lenient (a marked pair counts as a link) | 0.73 [0.71, 0.76] | 0.49 [0.45, 0.53] | 0.34 [0.32, 0.37] |
| *Context, E09, same 10 worlds, GCM:* PC | 0.79 | 0.53 | 0.38 |
| *Context:* iVAE hidden / full, as trained | 0.79 / 0.42 | 0.56 / 0.28 | 0.46 / 0.32 |
| *Context:* PC given the true H | 0.89 | 0.86 | 0.83 |

The paper row: `../E11_E13_report/table3_camuv.csv`. Plain-language report: `../E11_E13_report/E11_E13_report.pdf`.

## Against `READING_RULE.md` (fixed before the run)

- **R0, coverage:** 10 of 10 in every cell; the longest run took 18 min (cap: 2 h).
- **R1, more confounding:** F1 falls, -0.21 [-0.27, -0.17] from c = 4 to 10 and -0.13 [-0.16, -0.10] from 10 to 18, in 10 of 10 worlds each time.
  False links rise (12.9 -> 34.4 -> 59.8). The change in T-recall (0.86 -> 0.79 -> 0.76) is unclear at both steps.
- **R2, the marks:** reading them as "no link" helps at c = 10 (+0.03) and c = 18 (+0.05), 10 of 10 worlds; unclear at c = 4 (+0.006).

| Per graph | c = 4 | c = 10 | c = 18 |
|---|---|---|---|
| marked pairs: on true links / on pairs that only share a hidden cause / elsewhere | 0.4 / 0.5 / 0.7 | 1.0 / 6.8 / 2.2 | 0.9 / 20.2 / 0.8 |
| pairs that only share a hidden cause: exist / drawn as an arrow | 16 / 8 | 114 / 31 | 296 / 57 |

- **R3, directions:** 77 % / 70 % / 65 % of the true links it draws point the right way; the three intervals are above 50 % (lowest bound 58 %).
- **Context, paired gap in F1:** minus PC: -0.05 [-0.08, -0.02], 0.00 [-0.02, 0.01], +0.02 [-0.00, 0.04]. Minus iVAE hidden: below at the three c
  (-0.05, -0.03, -0.07). Minus iVAE full: above at the three c (+0.32, +0.25, +0.08).

| Time per world | c = 4 | c = 10 | c = 18 |
|---|---|---|---|
| median / max | 3.6 / 6.1 min | 6.5 / 11.8 min | 11.7 / 17.9 min |

## Worth knowing

- **Do not write that CAM-UV is worse than PC.** That holds at c = 4 only. At c = 18 its mean is slightly higher and the interval touches 0.
- **At c = 4 it draws 4.9 false links between variables that share no hidden cause; PC draws 0.7.** This is where it loses to PC.
- The comparison is not of tests alone: CAM-UV uses its own (HSIC on spline residuals), the E09 rows use GCM.

## Limits

- **CAM-UV is outside its assumptions here.** It assumes that causes add up (y = f1(x1) + f2(x2) + noise). Our MLP worlds mix all parents in one network.
  A low score says "does not work in these worlds", not "does not work where it was designed to".
- 10 worlds per cell, against 20 in E09. N = 1,000 only. At most 3 joint causes tested, alpha = 0.01, library defaults, no tuning.
- u is removed linearly before CAM-UV runs; the changes of variance that u causes stay in the data.
- For one seed the three c share the true graph. Intervals are not corrected for the number of comparisons. The E09 comparisons were announced as context.
- No LRpS + GES row in nonlinear worlds (see the E09a note).

## Files

`summary.csv`: official table (`proxy_summary.py`). From `columns.py`: `regime.csv`, `differences.csv` (R1, R2), `marks.csv`, `context.csv`, `per_world.csv`.
`marks.py`: second run, which also saves the marked pairs (the sweep does not).
Checks: the second run gives the same arrows in 30 of 30 worlds. F1 and false links recounted from the saved graphs: same numbers.
**Environment:** `pygam` is missing from the environment of E08-E10 although `pyproject.toml` asks for it. E11 ran in `2026-ivae/.venv` (Python 3.14.7,
causal-learn 0.1.4.8, pygam 0.12.0) on the code of this branch.
