# E09a, E09b and E09c: how the results will be read (written before any of them started)

These tasks fill the three nonlinear columns of Table 3 (MLP worlds, c = 4, 10, 18, N = 1,000). The backlog sets no bar, so the
reading is fixed here, once for the three. Each task is read on its own: one task = one c = 20 worlds. All differences are
paired (same world); intervals are 95 % bootstraps over the 20 worlds. False links = C + O.

- **Test:** GCM gives the column (the policy of `common_analysis.ci_test_policy`). Fisher-z is reported next to it as the
  misspecified reference, never instead of it.
- **R1, does a learned proxy as trained help?** F1 minus F1 of PC without proxy, same test. "Helps" = interval above 0, "hurts" =
  interval below 0, otherwise "unclear". Read for each of the 8 learned proxies (4 encoders, full or hidden input).
- **R2, which method leads the column?** Highest mean F1 under GCM among the methods that do not use the true H: PC without proxy
  and the 8 learned proxies. It "leads clearly" if its paired difference with the runner-up has an interval above 0.
- **R3, does hiding the pair help?** F1 with the pair hidden minus F1 with full input, for each of the 4 encoders, same test.
- **R4, does the nonlinear test help?** F1 under GCM minus F1 under Fisher-z, for every method, same world and same proxy.
- **Sanity:** under GCM, PC given the true H should be the best or close to it. If it is not, look for a bug before reading the
  rest. Under Fisher-z it may be poor: that is the misspecification.

What these tasks cannot say, by design of the config: nothing on corrections (they are defined for Fisher-z only and are not in the
config), nothing on LRpS + GES in nonlinear worlds (not in the config), and nothing on the effect of N (N = 1,000 only).

Already known before the run: a pilot (`docs/COMMON_GROUND.md`, Section 6.1) ran MLP worlds at c = 10 and N = 5,000 on seeds 0-9, which
are among the seeds used here (0-19). It gave PC given H at F1 0.908 with GCM and 0.668 with Fisher-z.
