# E20: other training seeds of the encoders

**Answer.**
1. The 22 Dec result does not depend on how the networks happened to be trained: with two more trainings per encoder, D0, D1
   and D2b hold and D2a fails, as before, and the mean F1 gain from mirroring moves by at most 0.010 (bar 0.05).
2. For encoders that see all variables, one training per world was enough: training explains 5 to 8 % of the variance of the gain.
3. For encoders that do not see the tested pair (LPO) it was thin: training explains 43 to 49 %, and at c = 4 the gain is too
   small (0.01 to 0.04) to survive every training. It is solid at c = 10 and 18.

36 worlds (seeds 2100-2111, c = 4, 10, 18, N = 5,000), the 22 Dec worlds on purpose. 72 jobs (36 per training seed, seeds 1
and 2), 0 failures, 28 min on 8 workers. Commit run: `0992ac3`. `E20_model_seeds.yaml` unmodified; `E20_model_seeds_m2.yaml`
is the copy with `model_seed: 2` that it asks for.

F1 change under reflection [95 % CI], and worlds where it is positive. Training seed 0 = 22 Dec, cut to the same cells.

| Encoder | seed 0 (22 Dec) | seed 1 | seed 2 | positive in all three |
|---|---|---|---|---|
| VAE full | +0.135 [0.105, 0.162], 34/36 | +0.127 [0.098, 0.155], 34/36 | +0.134 [0.105, 0.162], 34/36 | 33/36 |
| iVAE full | +0.126 [0.098, 0.153], 35/36 | +0.116 [0.086, 0.146], 34/36 | +0.126 [0.097, 0.154], 34/36 | 34/36 |
| VAE LPO | +0.160 [0.123, 0.198], 36/36 | +0.167 [0.131, 0.204], 33/36 | +0.158 [0.119, 0.196], 32/36 | 30/36 |
| iVAE LPO | +0.165 [0.127, 0.203], 35/36 | +0.170 [0.134, 0.207], 34/36 | +0.160 [0.120, 0.200], 31/36 | 30/36 |

## Against `READING_RULE.md` (fixed before the run)

- **R0 met.** Data seed 2100 rerun with training seed 0, networks retrained: all 22 Dec tables come out identical.
- **R1 met.** Every rule passes or fails as on 22 Dec, for all encoders and trainings. D2a: 0.87 to 0.93 (full), 0.54 to 0.69
  (LPO), bar 1.5. As on 22 Dec, D1 is above its 5 % bar for LPO only when c is pooled: at c = 4 it is 5 %, lower bounds 3.5 to 4 %.
- **R2 met.** All lower bounds above 0. The three means differ by 0.008 to 0.010.
- **R3 met for full input, not established for LPO.** Spread between trainings against spread between worlds: 0.024 / 0.081
  (VAE full), 0.019 / 0.082 (iVAE full), 0.033 / 0.034 (VAE LPO), 0.033 / 0.038 (iVAE LPO). For LPO the average over c passes
  by a hair; taken cell by cell it fails at c = 4 and 18. The rule did not say which reading counts, so we do not claim it.
- **Yardsticks.** Two trainings of one encoder differ on 17 to 21 % of the links; an encoder and its mirror on 56 to 58 % (full)
  and 42 % (LPO).

## What to keep in mind

- **LPO at c = 4.** Training seed 2 gives +0.013 [-0.003, 0.027] (VAE) and +0.011 [-0.003, 0.024] (iVAE). Averaged over the
  three trainings: +0.027 [0.016, 0.040] and +0.029 [0.018, 0.041], 12 of 12 worlds. A small effect, not a general one.
- **For LPO, retraining flips as many fixed tests as mirroring** (14 % against 14 to 15 %; at c = 4 more, 7 to 8 % against 5 %).
  So a count of flipped tests alone does not show that the *sign* matters there. F1 does: retraining moves it by 0.017 on
  average with no preferred direction, mirroring raises it by 0.16. For full input the flips are 7 to 8 % against 24 to 25 %.
- **For LPO, "training seed" also redraws the 5 groups of variables.** The spread covers both and cannot be split here.
- **The published intervals stay valid.** Each world was trained independently, so its training noise is already in the spread
  between worlds. More trainings would make the LPO intervals within one c narrower, not shift them in a given direction.
- **Exceptions belong to the world more than to the training** for full input at c = 10: world 2105 loses 0.03 to 0.05 in all
  three trainings of both encoders (`exceptions.csv`).
- Retraining does not keep the scores equal. Recovery moves by 0.015 to 0.026 on average, by more than 0.05 in 3 (full) to 11
  (iVAE LPO) of 36 worlds, at most 0.24. These pairs are not "equal scores, different graphs" examples.

## Limits

The 22 Dec worlds again: this tests the training, not new worlds (E01 does). Linear, d = 30, N = 5,000. Three trainings per
world. The mean change of iVAE full is 0.010 lower with seed 1 than with seed 0 [-0.018, -0.002]: detectable, but small.

## Files

Official tables of `signed_report.py`: here for training seed 1, in `m2/` for seed 2. `compare.py` (written before the results
were read): `check_m0`, `verdict_by_training`, `f1_by_training`, `training_gaps`, `spread`, `graph_distance`, `levels`.
`posthoc.py` (after): `spread_ci`, `retraining_gaps`, `exceptions`. Plain-language report: `report/E20_report.pdf`.
