# E13: wrong number of latents, linear worlds, c = 10, N = 5,000

**Answer.**
1. A wrong k does not change any conclusion: 38 of 42 verdicts are the same as at the true k = 3, 4 move to or from "unclear", none is reversed.
2. Too many latents (k = 5) usually costs a little: 18 of 21 rows get worse, 7 of them by more than 0.02 of F1, the worst being PCA full (0.26 -> 0.16).
3. Too few (k = 2) mostly changes nothing (16 of 21 unclear), and even helps PCA and FA full as trained (+0.04, +0.03).
   At no k does any proxy, corrected or not, clearly beat PC without proxy (0.46).

20 worlds (seeds 0-19) x 19 proxies = 380 jobs, 1,460 rows, 0 failures. Commit run: `d69e0d4`. Config unmodified. 41 min on 8 workers.

F1, mean of 20 worlds (PC without proxy: 0.46 [0.43, 0.49]). "Full" = the encoder sees all variables, "hidden" = the tested pair is withheld:

| Proxy | k = 2 | k = 3 (true) | k = 5 |
|---|---|---|---|
| PCA / FA / iVAE full, as trained | 0.30 / 0.33 / 0.32 | 0.26 / 0.30 / 0.31 | 0.16 / 0.28 / 0.26 |
| PCA / FA / iVAE full, + variance | 0.43 / 0.43 / 0.45 | 0.45 / 0.44 / 0.48 | 0.44 / 0.39 / 0.45 |
| PCA / FA / iVAE full, half | 0.47 / 0.46 / 0.46 | 0.46 / 0.46 / 0.47 | 0.45 / 0.45 / 0.45 |
| PCA / FA / iVAE hidden, as trained | 0.43 / 0.43 / 0.43 | 0.44 / 0.44 / 0.44 | 0.42 / 0.42 / 0.43 |
| PCA / FA / iVAE hidden, + variance | 0.42 / 0.42 / 0.43 | 0.42 / 0.42 / 0.43 | 0.41 / 0.41 / 0.42 |
| PCA / FA / iVAE hidden, calibrated | 0.33 / 0.38 / 0.39 | 0.34 / 0.38 / 0.38 | 0.30 / 0.36 / 0.35 |
| PCA / FA / iVAE hidden, half | 0.45 / 0.45 / 0.45 | 0.44 / 0.45 / 0.45 | 0.44 / 0.44 / 0.44 |

*Context, E08b, same worlds:* LRpS + GES 0.93, PC given the true H 0.98. Plain-language report: `../E11_E13_report/E11_E13_report.pdf`.

## Against `READING_RULE.md` (fixed before the run)

- **R0, sanity:** the 140 jobs shared with E08b give the same graphs (500 of 500).
- **R1, wrong k, as trained.** k = 5 hurts 5 of 6: clearly for PCA full (-0.10 [-0.12, -0.07]) and iVAE full (-0.04 [-0.06, -0.03]), small for the three
  hidden ones (-0.01 to -0.02); FA full unclear. k = 2 helps PCA full (+0.04 [0.03, 0.05]) and FA full (+0.03 [0.02, 0.04]), hurts iVAE hidden (small,
  -0.008) and is unclear for the other three.
- **R2, wrong k, with corrections.** k = 5 hurts 13 of 15 (5 by 0.03 to 0.04, 8 small). k = 2 hurts 2 of 15 (variance on iVAE full, -0.03, and on PCA
  full, -0.02), 13 unclear.
- **R3, survival.** (a) As trained, all six proxies are below PC at every k: 12 of 12 survive. (b) Corrections against uncorrected: 26 of 30 survive.
  The 4 others concern hidden inputs and move to or from "unclear" (variance on PCA and FA at k = 2, half on PCA at both k).
- **R4, k against input.** Largest change due to k: 0.10 (PCA), 0.03 (FA), 0.04 (iVAE). Hiding the pair changes F1 by +0.18, +0.14, +0.13.

## Why

| As trained | R2(H given proxy), k = 2 / 3 / 5 | leakage, k = 2 / 3 / 5 | F1, k = 2 / 3 / 5 |
|---|---|---|---|
| PCA full | 0.48 / 0.68 / 0.76 | 0.041 / 0.046 / 0.082 | 0.30 / 0.26 / 0.16 |
| iVAE full | 0.47 / 0.69 / 0.76 | 0.042 / 0.043 / 0.083 | 0.32 / 0.31 / 0.26 |
| iVAE hidden | 0.44 / 0.61 / 0.69 | 0.016 / 0.018 / 0.024 | 0.43 / 0.44 / 0.43 |

- **From k = 3 to 5, recovery rises while the graph gets worse.** Leakage nearly doubles for full input. This fits the paper's message that recovery
  does not decide the graph. It does not isolate the sign of the coupling: this task never measures it.
- **k = 2 "helps" full input because a smaller proxy does less damage,** not because it is better: k = 0 (PC) is better still.
- The calibrated rule suffers most systematically from k = 5: 12 to 19 more false links.

## Limits

- **The two errors are not of equal size:** one latent missing, two in excess. Do not write that too many is worse than too few.
- One c, one N, linear worlds, q = 3, one training seed for iVAE, no VAE. No LRpS + GES row in the config, so the promotion rule cannot be applied.
- 42 comparisons without multiplicity correction. The small isolated ones (iVAE hidden at k = 2) should not be quoted.
- k = 3 repeats E08b: it is not new evidence.
- The comparison of every row with PC (`against_pc.csv`: 0 of 63 above, 50 below, 13 unclear) was added after seeing the results.

## Files

`summary.csv`: official table (`proxy_summary.py`; `naive` = variance, `posterior` = calibrated). From `columns.py`: `regime.csv`, `wrong_k.csv` (R1, R2),
`survival.csv` (R3), `size.csv` (R4), `why.csv`, `rerun.csv` (R0), `against_pc.csv`.
Checks: F1 and false links of the 1,460 rows recounted from the saved graphs: same numbers. 38 jobs (seeds 4 and 13, all proxies) rerun from
scratch, encoders retrained: 146 of 146 graphs identical.
