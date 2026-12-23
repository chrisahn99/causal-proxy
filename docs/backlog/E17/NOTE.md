# E17: unmodified encoders with matching scores

**Answer.**
1. Untouched encoders with equal scores do not give the same graph, but the gap is small: 11 to 14 % of the links differ
   (58 to 63 % between a proxy and its mirror image) and F1 differs by only 0.01 to 0.02.
2. They do not show the effect of the *sign*: matched encoders are near-copies whose errors point the same way (correlation
   of the signed term +0.998; about -0.98 for a mirror image).
3. So E17 does **not** answer "the reflection is artificial". The reflection stays an instrument, not something seen here.

60 worlds (seeds 2360-2379, c = 4, 10, 18, N = 5,000), 60 jobs, 0 failures, 9 min on 8 workers. Commit run: `9ae4df0`.
Config unmodified. Full-input encoders only: PCA, FA, 5 VAE and 5 iVAE per world, hence 66 pairs per world.

| c | matched pairs (0.01 / 0.005) | worlds | links that differ [95 % CI] | F1 gap | loose match (0.03 / 0.02) |
|---|---|---|---|---|---|
| 4 | 403 | 20 | 13.7 % [12.0, 15.8] | 0.020 | 17.4 % [15.3, 19.8] |
| 10 | 457 | 20 | 11.2 % [10.2, 12.3] | 0.012 | 15.7 % [13.8, 17.8] |
| 18 | 617 | 20 | 11.4 % [10.6, 12.3] | 0.010 | 13.4 % [12.5, 14.3] |

## Against `READING_RULE.md` (fixed before the run)

- **R1** met: every world holds a matched pair.
- **R2** (lower bound above 10 %) met at every c, barely at c = 10 and 18. The bar was too kind: it is passed by near-copies.
- **R3**: two thirds of the matches are the same kind of encoder with another training seed. Taken alone, this group passes
  only at c = 4 (lower bounds 12.2, 9.9, 9.8 %). Different kinds pass at c = 4 and 18, not at c = 10 (11.3, 9.8, 11.2 %).
- **R4**: 0.005 is tight at c = 4 (mean leakage 0.12), loose at c = 18 (0.018). With a relative tolerance of 10 %, R2 holds
  at c = 4 only (lower bounds 13.7, 9.97, 9.4 %).
- The distance shrinks as the match gets tighter (`closeness.csv`): 11, 9 and 4 % when leakages agree within 2 %.

## Post hoc, designed after reading the tables

- **Directions** (`directions.py`, no training): matched encoders share 99.5 % of their variance, and 5.6 % of the frozen
  tests change, against 25 % for a mirror image. Partial correlations move by 0.008 on average, against 0.110.
- **Matching on averages** (`averages.py`). The official match compares leakage pair by pair. Papers would print the
  averages. At c = 4, PCA matches another kind on averages but not pair by pair in 19 cases (7 worlds): 53 % of the links
  differ and PCA's F1 is lower in all 19, by 0.18 on average. Example, seed 2371: recovery 0.458 and 0.458, leakage 0.081
  and 0.077, F1 0.18 and 0.41. This is a natural case of "equal average scores, different graphs". The cause is *which
  pairs* carry the leakage, not its sign (correlation +0.91). Exploratory: 7 worlds, found after looking.

## What the paper may and may not say

- May: near-identical trained proxies still disagree on about one link in nine. Equal *average* scores can hide a large
  difference between graphs (if confirmed on new worlds).
- May not: "encoders with matching scores naturally give very different graphs", or "natural encoders differ in sign".

## Limits

No LPO encoder in the config, so the natural contrast in direction predicted by Section 4 of the paper (full input against
pair withheld) is not tested. Linear worlds, N = 5,000 only. The mirror figures (58 to 63 %) come from the 22 Dec worlds.

## Files

`c4/`, `c10/`, `c18/natural.csv`: official tables. `reading.py`: `matched`, `composition`, `leak_scale`, `closeness`,
`yardstick`. `directions.py`: `directions`, `directions_pairs`. `averages.py`: `matched_on_averages`.
Check: the 3 jobs of seed 2371 rerun from scratch, encoders retrained, give identical tables.
