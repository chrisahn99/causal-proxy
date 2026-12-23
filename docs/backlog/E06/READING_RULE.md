# E06: how the result will be read (written before E06 started)

`docs/BACKLOG.md` asks two questions and sets no bar, so the bars are fixed here. They are ours. Unit = world (6 parameter
draws per cell); the 200 fresh samples and the pairs are averaged within a world first.

- **B1, is the bias the predicted one?** Pure-child worlds, no correction. The partial correlation of a pair is multiplied by
  the sign of the product of its two loadings, so that worlds can be averaged. Theory: -1/(c-1) with full input, +1/c with the
  pair withheld. Met if the mean over worlds is within 0.005 of the theory at c = 6 and 18, N = 1,000 and 5,000, for the exact
  posterior and for PCA. The official table gives |target| only; the signed value is added by `signed_bias.py`.
- **B2, is the test itself calibrated?** Pure-child worlds, no correction: standard deviation of the statistic between 0.95
  and 1.05. Then the wrong decisions come from a wrong target, not from a badly scaled test.
- **B3, do the matching corrections give a usable test?** Full + variance and pair withheld + calibrated: |target| below 0.005
  and rejection rate between 0.5 % and 2 % for a nominal 1 %. (On 22 Dec at c = 10: 0.4-0.5 % and 2.2-2.3 %, so a failure
  is likely; it will be reported as one.)
- **B4, sparse worlds (c = 4 and 18, with X-X edges), non-adjacent pairs:** no bar on the bias, which has no closed form
  there. Same reading as B3 for the two corrections with the exact posterior.
