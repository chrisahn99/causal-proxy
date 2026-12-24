# E08a, E08b and E08c: how the results will be read (written before any of them started)

These tasks fill three columns of Table 3 (linear worlds, c = 4, 10, 18). The backlog sets no bar, so the reading is fixed
here, once for the three. Each task is read on its own. **Cell** = one c and one N (20 worlds). All differences are paired
(same world, same N); intervals are 95 % bootstraps over the 20 worlds. False links = C + O.

- **Headline of the column:** skeleton F1 at N = 5,000 (the default of `common_analysis.table1`). N = 1,000 and 20,000 are given
  next to it, never dropped.
- **R1, does a learned proxy as trained (no correction) help?** F1 minus F1 of PC without proxy. "Helps" = interval above 0, "hurts" =
  interval below 0, otherwise "unclear". Read for each of the 8 learned proxies in each N.
- **R2, which method leads the column?** Highest mean F1 among the methods that do not use the true H. It "leads clearly" if its
  paired difference with the runner-up has an interval above 0.
- **R3, is a correction promoted?** The rule of `docs/SIGNED_COUPLING.md`, Section 1, coded as in `signed_analysis.py`: against the
  same proxy without correction, false links go down (upper bound < 0), T-recall falls by at most 0.02 (mean), and F1 is not
  below LRpS + GES (upper bound of the difference >= 0). 20 learned proxy x correction pairs are tried in each cell, and one
  passed by luck in E04b. So a correction counts as a remedy **for the column** only if it passes at all three N.
- **R4, does more data help?** F1 at N = 20,000 minus N = 1,000, for PC, PC given H, LRpS + GES and each learned proxy.
- **Sanity:** PC given the true H should be the best or close to it. If it is not, look for a bug before reading the rest.

For full-input proxies, `naive` and `posterior` are the same correction by construction: they are counted once.
The three N of a world are nested, and the 20 worlds have the seeds of `core.yaml`.
