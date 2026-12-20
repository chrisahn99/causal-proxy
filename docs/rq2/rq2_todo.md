# RQ2: still to do

Work left out of the report (`docs/rq2/rq2_findings.html`) because it has not been done yet.
Moved out of the report on 2026-12-11. Section numbers refer to the report.

## T7: orientations and footprints

Not written. The data exist in the T0 runs (`results/proxy/rq2_leave_pair_out`). First numbers (`pc_always`):

- orientation accuracy, xproj: 0.58 in-sample -> 0.49 with leave-pair-out (more reversed edges);
- footprint recall (latent -> X edges): xproj 0.95 -> 0.56, iVAE 0.74 -> 0.32.

Leave-pair-out lowers both, contrary to prediction 2.6 of the research direction. The cause has not been
investigated. Once written, revisit the conclusions of the report: they currently cover the skeleton only.

## Open questions

1. **Is the noisy oracle an optimistic reference?** (T3, item 4.) At equal span R² and with almost no leakage,
   xproj with leave-pair-out leaves twice as many confounded pairs linked as the noisy oracle (38% vs 18%;
   3 confounders, 30 children, linear). Uneven recovery does not explain it (worst confounder at span 0.88).
   Hypothesis: the noisy oracle's error is independent of X, so the observed variables in the conditioning set
   still add information on H, while a proxy learned from X has already used it. Check: a noisy oracle built as
   E[H|X] plus noise orthogonal to X, or T5 with larger conditioning sets. If confirmed, part of the gap left after
   leave-pair-out in T1 is not leakage.
2. **Why do proxies add confounded spurious edges at large N?** (T2, item 5.) At N = 20 000: xproj `lpo_exact`
   56.5 spurious confounded edges per world, leak-free R² 0.5 proxy 48.7, naive PC 44.5. The noisy oracle shows it
   too, so it is not leakage. Mechanism unknown.
3. **Why does leave-pair-out hurt orientation and footprints?** See T7 above.

## Tests still to run

1. **Non-linear encoders for ẑ (next).** xproj and PCA are linear, while half of the T0-T4 worlds are MLP, where
   xproj explains less of H (span R² 0.55 vs 0.69 in linear worlds, T0). Section 9 shows that with GCM a proxy
   needs R² ≳ 0.9 to help, so this is the main open lever. Add a non-linear "best encoder": E[H|X] by non-linear
   regression (MLP or gradient boosting, fitted with H), with leave-pair-out, run under GCM. First a cheap check:
   cross-validated R²(H|X), linear vs non-linear, in the T0 MLP worlds. If the non-linear R² is not much higher,
   the MLP worlds are an M1 regime whatever the encoder.
2. **T2 with the iVAE.** Left out for cost (about 10 h for the full design). Reduced run: iVAE in-sample and
   `lpo_blocks` K = 5, N in {1 000, 5 000, 20 000}, children {2, 5, 15} x {linear, MLP}, 3 seeds (54 worlds, about
   1-1.5 h at 7 workers). Question: does the iVAE's leave-pair-out gain also vanish as N grows? Then add the iVAE to
   Figure 2 / Table 6.
3. **T6b: derived G01.** Derived G01 data from `experiments/marcos` (same DAGs and hidden roots, linear redraw,
   2 000 rows, 10-level environment): oracle F1 0.88 -> 0.97, in-sample best linear encoder 0.86, below naive PC.
   The closest benchmark to the leakage regime, and it has a real u, so the iVAE can run too. The generator
   (`scripts/make_derived_benchmarks.py`, `src/cei_ivae/benchmarks/derived.py`) has to be brought over from that
   branch. (Root-masked G01 with a non-linear test is done: Section 9.)
4. **Other benchmarks.** G04, P03 and B09 from the same benchmark batch are not in T6 yet.
5. **Optional: T2 and T3 MLP worlds under GCM.** Expensive (a dense d = 30 world takes 2-5 h per PC run under
   GCM) and, after Section 9, unlikely to change the picture unless the encoders change.
