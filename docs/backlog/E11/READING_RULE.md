# E11: how the results will be read (written before the run started)

E11 fills the CAM-UV cells of the "no proxy" rows of Table 3 (MLP worlds, N = 1,000). The backlog sets no bar, so the reading is fixed
here. **Cell** = one c (4, 10, 18), 10 worlds (seeds 0-9). For one seed the three c share the same true X-X graph. Differences are
paired by seed; intervals are 95 % bootstraps over worlds. False links = C + O.

- **Score:** skeleton F1 under the rule of `docs/COMMON_GROUND.md`: only the arrows of CAM-UV are links. A pair it marks as confounded
  (UBP/UCP: "a hidden variable is involved, direction not given") is not a link. The lenient variant (a marked pair counts as a
  link) is always shown next to it, never instead of it.
- **The marks need a second run.** The sweep saves the arrows and the set of marked variables, not the marked pairs. After the official
  run, `marks.py` reruns CAM-UV on the 30 worlds and saves the pairs. This gives the lenient score, and it is also the
  repeatability check: its arrows must equal those of the official run.
- **R0, coverage first.** Runs at the 2-hour cap have no score. Fewer than 8 of 10 finished: no verdict in that cell. 8 or 9: the
  verdict must survive the worst case (missing scores set to 0, then to 1).
- **R1, does more confounding hurt?** F1 at c = 10 minus c = 4, and at c = 18 minus c = 10. "Falls" = interval below 0, "rises" = above
  0, otherwise "unclear". Same reading for T-recall and false links.
- **R2, do the marks help?** F1 with marks as no link minus F1 with marks as links. Also where the marks fall: true links (T), pairs that
  share a hidden cause without being linked (C), other pairs (O).
- **R3, are the arrows right?** Among true links that CAM-UV draws, the share with the direction of the true DAG (chance: 0.5). The
  columns `ahp` and `ahr` compare with a CPDAG and are kept in the tables, but they punish a method that orients every link.
- **Time:** median and maximum per cell, 8 processes on a laptop.

**Side by side with Table 3.** E11 has no other method. The E09 rows on the same worlds (seeds 0-9 only, GCM) are shown as context: PC, PC
given H, and the iVAE rows. The paired gap "CAM-UV minus PC" is given with its interval, labelled as context.

**If CAM-UV scores very low,** check the tool before blaming the method: one post hoc run where its assumptions hold better (no hidden cause,
i.e. H removed from the same worlds) may be added, labelled as post hoc.

**Known before the run.** Timing only: 135 s for one world at d = 30, N = 1,000. No score of CAM-UV was looked at. The E09 numbers are known.
**Environment.** `pygam` is missing from the environment used for E08-E10, so E11 runs in another one (Python 3.14, same causal-learn 0.1.4.8).
Both build the same worlds up to rounding.
