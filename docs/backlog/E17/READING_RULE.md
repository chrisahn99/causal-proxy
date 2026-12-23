# E17: how the result will be read (written before E17 started)

`docs/BACKLOG.md` sets no bar for E17, and a graph distance is above 0 by construction, so the reading is fixed here.
Main tolerance: the strict one of `signed_analysis.natural_tables` (recovery within 0.01, mean per-pair leakage gap within
0.005). The loose one (0.03 / 0.02) is reported next to it.

- **R1, do natural matches exist?** At least 10 of the 20 worlds of a cell hold a matched pair. Below that, the cell is
  reported as "too few matches", whatever its distance.
- **R2, do matched encoders disagree?** Lower 95 % bound (worlds) of the mean Jaccard distance above 0.10, i.e. more than
  one link in ten differs. The bar is ours.
- **R3, is it more than retraining the same model?** Matched pairs are split into "same kind, other training seed" and
  "different kinds". If only one group passes R2, the claim is restricted to that group.
- **R4, is the leakage tolerance really tight?** 0.005 is absolute. It is compared with the mean leakage of the encoders,
  and the result is repeated with a relative tolerance (leakage gap at most 10 % of the pair's mean leakage).
- **Yardstick, not a bar:** the distance between a proxy and its mirror image at the same c and N (22 Dec study, E01).
