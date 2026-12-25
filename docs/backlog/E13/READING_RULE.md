# E13: how the results will be read (written before the run started)

Question: what happens when the encoder is told the wrong number of hidden causes? True number q = 3; k = 2 (q-1), 3 (q), 5 (q+2). Linear
worlds, c = 10, N = 5,000, 20 worlds (seeds 0-19). The backlog sets no bar, so the reading is fixed here. All differences are paired by
world; intervals are 95 % bootstraps over worlds. False links = C + O. Six proxies: PCA, FA, iVAE, each with full input ("full") or the
tested pair withheld ("hidden"). For full input, `naive` and `posterior` are the same correction and are counted once.

- **R0, sanity.** The 140 jobs at k = q and without proxy are the same jobs as in E08b. They must give the same graphs. They are a rerun,
  not new evidence. New here: k = 2 and k = 5.
- **R1, does a wrong k hurt the proxy as trained?** F1 at k = 2 minus k = 3, and at k = 5 minus k = 3, for each of the 6 proxies (12 comparisons).
  "Hurts" = interval below 0, "helps" = above 0, otherwise "unclear". A clear change below 0.02 of F1 is called "small".
- **R2, the same with each correction** (variance, calibrated, half): 6 proxies x 2 wrong k x 2 or 3 corrections = 30 comparisons.
- **R3, do the conclusions of the k = q column survive?** Two verdicts are recomputed at each k and compared with those at k = 3:
  (a) each proxy as trained against PC without proxy (helps / hurts / unclear); (b) each correction against the same proxy uncorrected.
  A verdict "survives" if it is the same word. A move to or from "unclear" is counted apart from a real reversal (helps <-> hurts).
- **R4, is choosing k as important as choosing the input?** For each encoder and k: the largest |F1 change| due to k, next to the F1 change
  from full to hidden input at k = 3. Descriptive.
- **Why:** recovery (`span_r2_pair`), leakage (`leak_nonadj`), C-links and O-links at each k. Descriptive.

**What this config cannot say.** LRpS + GES and PC given H are not in it. The promotion rule for corrections needs LRpS + GES, so no correction
can be promoted here. The E08b rows on the same worlds are shown as context. One N, one c, linear worlds, one training seed for iVAE.

**No multiplicity correction.** With about 40 comparisons in R1 and R2, one or two "clear" results can come from luck alone. Isolated ones are not to be
quoted; patterns shared by several proxies are.
