# E10: classical baselines without a proxy (FCI, JCI-FCI, GES), linear worlds

**Answer.**
1. None of the three solves the problem. Skeleton F1 at N = 5,000: FCI and JCI-FCI 0.74 at c = 4 and about 0.40 at c = 10; GES 0.68 at c = 4.
2. They fail in opposite ways. FCI draws few false links but marks up to half of the true ones `<->` ("hidden cause, no link"). GES finds
   almost every true link and adds 23 to 84 false ones.
3. One run of 110 did not finish: FCI, c = 10, N = 5,000, seed 4 (2-hour cap). GES at c = 10, N = 5,000 was **not run** (excluded by the config).

40 worlds x N (seeds 0-9, 2 c, 2 N) = 40 jobs, 110 rows, 0 failures, 1 timeout. Commit run: `de94c69` (code and configs identical to
`7a9f00c`). Config unmodified. 2 h 53 min on 8 workers.

F1, mean and 95 % interval over 10 worlds. In brackets after FCI and JCI-FCI: F1 if `<->` counted as a link (lenient).

| Method | c = 4, N = 1,000 | c = 4, N = 5,000 | c = 10, N = 1,000 | c = 10, N = 5,000 |
|---|---|---|---|---|
| FCI | 0.73 [0.68, 0.77] (0.81) | 0.74 [0.69, 0.79] (0.80) | 0.47 [0.42, 0.51] (0.59) | 0.41 [0.36, 0.47] (0.55), 9 of 10 finished |
| JCI-FCI | 0.74 [0.69, 0.78] (0.81) | 0.74 [0.69, 0.79] (0.80) | 0.46 [0.41, 0.50] (0.59) | 0.40 [0.34, 0.46] (0.53) |
| GES | 0.70 [0.67, 0.74] | 0.68 [0.63, 0.72] | 0.39 [0.36, 0.42] | not run |
| *Context, E08, same 10 worlds:* PC | 0.81 | 0.79 | 0.55 | 0.48 |
| *Context:* LRpS + GES | 0.89 | 0.87 | 0.89 | 0.93 |
| *Context:* PC given the true H | 0.97 | 0.98 | 0.98 | 0.99 |

The paper rows: `../E10_report/table3_no_proxy.csv`. Plain-language report: `../E10_report/E10_report.pdf`.

## Against `READING_RULE.md` (fixed before the run)

- **R0, coverage:** 10 of 10 in every cell that ran, except FCI at c = 10, N = 5,000 (9 of 10). The FCI mean there leaves out a hard world: on the
  same world JCI-FCI scores 0.25, the lowest of its cell. With the missing score set to 0 or 1, the FCI mean is 0.37 or 0.47.
- **R1, leader:** no clear leader; FCI and JCI-FCI are tied in all four cells. Post hoc pairs: GES is below both at c = 4, N = 5,000
  (-0.07 [-0.12, -0.01]) and at c = 10, N = 1,000 (-0.07 to -0.08), unclear at c = 4, N = 1,000.
- **R2, how u enters:** unclear in all four cells, at most 0.01 of F1. At c = 4, N = 5,000 the scores are identical in every world.
- **R3, the marks:** reading `<->` as "no link" *lowers* F1 in all 8 method x cell comparisons (-0.05 to -0.14); at c = 4, N = 5,000 only just (upper
  bound -0.0004). JCI-FCI at c = 10, N = 5,000 draws 42.9 `<->`: 14.9 on true links, 27.5 on pairs that only share a hidden cause, 0.5 elsewhere.
- **R4, more data (5,000 minus 1,000):** at c = 10, F1 falls for JCI-FCI (-0.06 [-0.11, -0.01]). For FCI it falls on the 9 finished worlds (-0.07) but
  not in the worst case. At c = 4 it is unclear for both; GES falls (-0.03 [-0.06, -0.00]).

| Time per world, median / max | c = 4, N = 1,000 | c = 4, N = 5,000 | c = 10, N = 1,000 | c = 10, N = 5,000 |
|---|---|---|---|---|
| FCI | 0.7 s / 10 s | 6 s / 50 s | 10 s / 69 s | 19 min / over 2 h |
| JCI-FCI | 0.3 s / 5 s | 1.6 s / 16 s | 5 s / 32 s | 7 min / 53 min |
| GES | 0.7 s / 1.2 s | 1.0 s / 1.6 s | 6 s / 144 s | not run |

## Worth knowing

- **Do not write that FCI is worse than PC without naming the scoring rule.** With `<->` as no link it is below PC in every cell (-0.05 to
  -0.09; at c = 4, N = 5,000 only just). With `<->` as a link it is level with PC at c = 4 (at most +0.006) and above it at c = 10 (+0.05).
  It stays below LRpS + GES either way.
- **The rule is not what sinks FCI** (post hoc, `mag_check.py`). FCI aims at a graph (the MAG) that may join two confounded variables with an arrow
  when one causes the other indirectly. A perfect MAG would score 0.97 at c = 4 and 0.83 at c = 10, and at most 0.5 of the false links of FCI
  per graph are of that legitimate kind. FCI loses because it puts `<->` on true links, which is always an error, even against the MAG.
- **GES alone against LRpS + GES** (context): 0.39 against 0.89 at c = 10, N = 1,000. Same search; the cleaning step before it makes the difference.
- **FCI is not repeatable to the bit.** causal-learn iterates over Python sets, so the graph depends on `PYTHONHASHSEED`, which the sweep does not fix.
  Effect: at most 0.004 on a cell mean, at most 0.04 on one world. Same hash seed, same graph (60 of 60 runs). GES repeats exactly.

## Limits

- 10 worlds per cell, against 20 in E08. The four cells share seeds 0-9 and the two N of a world are nested.
- The N = 5,000 cells of FCI and JCI-FCI rerun the worlds of the December pilot; they confirm it and are not new evidence. That pilot, without a cap,
  gave F1 0.246 to FCI on the world that did not finish here (after 3.5 h).
- The cap is wall-clock time with 8 processes on one laptop. A faster machine or another FCI implementation would finish more runs.
- Conditioning sets of at most 3 variables and alpha = 0.01, as for PC. GES uses BIC and has no alpha. Linear worlds, ER graphs of degree 2, d = 30, q = 3.
- The comparisons with E08 were announced as context, not as verdicts. Intervals are not corrected for the many comparisons.

## Open cell

The config leaves GES out at c = 10, N = 5,000. The only cost known at N = 5,000 with more confounding is the c = 18 pilot (median 37 min, max 2.8 h).
At c = 10, N = 1,000 GES took 144 s at most here, so the cell looks affordable. Not run: it needs a copy of the config under a new name.

## Files

`summary.csv`: official table (`proxy_summary.py`; its `n` counts the timeout as a row, the FCI mean at c = 10, N = 5,000 is over 9). From `columns.py`:
`regime.csv` (coverage, means, intervals, times), `leaders.csv` (R1), `differences.csv` (R1 to R4), `marks.csv` (R3), `per_world.csv`, `context.csv` (E08 rows
on the same worlds). From `mag_check.py`: `mag_check.csv`. From `repeat_one.py`: `repeat.csv` (4 repeats of 60 runs).
Checks: F1 and link counts recounted from all saved graphs: same numbers. 30 of the 40 jobs (all but c = 10, N = 5,000) rerun from
scratch: GES identical, FCI-type F1 identical except in 10 of 60 runs (at most 0.027 apart, see above). 97 project tests pass.
