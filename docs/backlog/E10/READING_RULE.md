# E10: how the results will be read (written before the run started)

E10 fills the classical "no proxy" cells of Table 3 (linear worlds): FCI, JCI-FCI and GES. The backlog sets no bar, so the reading
is fixed here. **Cell** = one c (4, 10) and one N (1,000, 5,000), 10 worlds (seeds 0-9). Differences are paired (same world, same N);
intervals are 95 % bootstraps over worlds. False links = C + O.

- **Score:** skeleton F1 under the rule of `docs/COMMON_GROUND.md`: an FCI `<->` means "hidden common cause, no direct edge", so it is
  not a link (`skel_f1`). Two variants are always shown next to it, never instead of it: strict (`o-o` is no link either) and lenient
  (`<->` counts as a link, `proj_f1`). GES has one score only.
- **Three kinds of missing cell, never mixed:** "did not finish" (the run hit the 2-hour wall-clock cap), "not run" (GES at c = 10,
  N = 5,000, excluded by the config) and "failed" (error).
- **R0, coverage first.** Each mean is given with the number of worlds that finished. Runs that hit the cap have no score and are the
  hard worlds, so a mean over finished worlds is flagged as such. If fewer than 8 of 10 finish, no verdict is read in that cell. If
  8 or 9 finish, a verdict is read on the finished worlds and must survive the worst case (missing scores set to 0, then to 1).
- **R1, which of the three leads the cell?** Highest mean F1; "clearly" if the paired difference with the runner-up has an
  interval above 0.
- **R2, does it matter how u enters?** JCI-FCI (u is a node) minus FCI (u is always conditioned on), in F1.
- **R3, do the FCI marks help?** For FCI and JCI-FCI, F1 with `<->` as no link minus F1 with `<->` as a link. Also the share
  of `<->` marks that fall on true links (T), on pairs that share a hidden cause without being linked (C) and on other pairs (O).
- **R4, more data:** F1 at N = 5,000 minus N = 1,000, on the worlds that finished at both.
- **Time:** median and maximum per cell, with the number of runs at the cap. Times are for 8 processes sharing a laptop.

**Side by side with Table 3.** E10 has no PC, no LRpS + GES and no learned proxy. No verdict above depends on another task. The report
will also show the E08 rows on the same worlds (seeds 0-9 only), labelled as context.

**Known before the run.** The pilot of 21-22 Dec (`docs/COMMON_GROUND.md`, Section 6.3) ran FCI and JCI-FCI without a cap on these very
worlds at N = 5,000: F1 0.74 at c = 4 and 0.40 at c = 10 for both, FCI up to 3.5 h. So those four cells are a rerun, not new
evidence, and some FCI runs at c = 10 are expected to hit the cap. New here: N = 1,000, and GES.
