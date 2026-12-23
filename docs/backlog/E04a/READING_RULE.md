# E04a and E04b: how the results will be read (written before either started)

The question: does each correction keep its pattern (right for one encoder input, wrong for the other) at c = 4, 10, 18 and
N = 1,000, 5,000, 20,000? The backlog sets no bar, so the reading is fixed here, once for both halves. Each half (6 worlds per
cell) is read on its own. "Holds in a cell" = the 95 % world bootstrap excludes 0 on the predicted side **and** at least 5 of
the 6 worlds go that way. All differences are paired: same world, same proxy, correction minus no correction. False links =
C + O.

- **P1, variance repairs full input:** false links go down. Read for the exact posterior and for each learned proxy.
- **P2, variance does not repair the pair-withheld input:** mean |partial correlation| of the confounded, non-adjacent pairs
  on the frozen bank goes up. The change in false links is given next to it; on 22 Dec it was small.
- **P3, calibration harms the pair-withheld input when there are X-X edges:** links between unconfounded, non-adjacent pairs
  (O) go up.
- **P4, is the matching correction enough?** Exact posterior, full + variance: at most 1 false link more than with the true H
  (upper bound). Learned proxies: the promotion rule of `docs/SIGNED_COUPLING.md`, Section 1, applied per cell.
- **A pattern "is kept"** if it holds in all 9 cells for the exact posterior. For learned proxies the number of cells out of 9
  is reported. Cells where it fails are named, not averaged away.
- With 6 worlds an interval is coarse. The two halves are compared cell by cell; pooling (12 worlds) is shown only in the
  common report and labelled as such.
