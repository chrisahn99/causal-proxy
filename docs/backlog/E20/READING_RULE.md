# E20: how the result will be read (written before E20 started)

`docs/BACKLOG.md` sets no bar for E20. Known when this was written: the 22 Dec results (training seed 0), including the
baseline below. Not known: anything from training seeds 1 and 2.

**Baseline.** E20 has N = 5,000 only and no PCA. It is compared with the 22 Dec study cut down to the same cells (VAE and
iVAE, N = 5,000, same 36 worlds), not with `docs/signed_coupling/verdict.csv`, which averages N = 1,000 and 5,000.

- **R0, comparable runs.** Data seed 2100 rerun with training seed 0 gives the 22 Dec tables again. If not, differences
  between training seeds are mixed with differences of environment, and are reported as such.
- **R1, same verdict.** Each rule of `docs/SIGNED_COUPLING.md` (D0, D1, D2a, D2b; four encoders) passes or fails in the
  same way for training seeds 0, 1 and 2. D2a fails at seed 0, so "same" means that it fails again.
- **R2, same effect on the graph.** For each encoder: (a) the mean F1 change under reflection has a lower 95 % bound above 0
  for every training seed; (b) the largest and smallest of the three means differ by at most 0.05. The bar 0.05 is ours,
  about a third of the smallest full-grid effect at seed 0 (0.126 to 0.165).
- **R3, was one training per world enough?** The spread of the F1 change between trainings of one world (standard deviation,
  world removed) is below the spread between worlds of the same c. If not, one-training results need more trainings.
- **Yardsticks, not bars:** the distance between the graphs of two trainings of the same encoder, next to the distance
  between a proxy and its mirror image; and the number of worlds, out of 36, where the F1 change is positive in all three.

**Scope of "training seed".** It sets the initial weights, the order of the rows and the train/validation split. For the
encoders that do not see the tested pair (`lpo_blocks`) it also redraws which variables are grouped into the 5 blocks, so
for them the spread covers both things and cannot be split.

Both training seeds are reported, whatever they say. The worlds are those of 22 Dec: E20 tests the *training*, it is not a
repeat on new worlds (that is E01).
