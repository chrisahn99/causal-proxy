# E21: the 22 December study, rebuilt from a clean clone

**Answer.**
1. The published tables come back on another computer (Windows, Python 3.11). The 65 lines of `verdict.csv` give the same answer, including the failure of D2a.
2. Outside the `draw` arm, 4,722 of 4,725 numbers are identical. The other three differ by one unit in the last digit.
3. The `draw` arm depends on the computer: 110 of its 532 numbers change, by at most 0.003 on F1 and 0.6 false link (means). No verdict changes.

170 jobs, no failure, about 2 h 50, commit `9ae4df0`, code and configurations unchanged. 97 tests passed before the run.

## Rule set before the run (header of `comparer_e21.py`)

- Rows without a neural network: gap below 0.1%. **Met** (identical).
- VAE and iVAE rows: rebuilt mean inside the published interval, or gap below 0.02. **Met**.
- Same verdicts everywhere. **Met**.
- `draw`: known to depend on the computer, counted apart. 13 numbers go past the bound used for the neural rows.

## Why `draw` changes, and the fix (not applied)

The noise is added along the eigenvectors of a covariance matrix, whose sign is arbitrary. With one sign reversed, 3 of 12 graphs stay the same for the exact proxy and 0 of 12 for PCA; with the fix, 12 of 12 for both (`controle_draw.py`).

In `BlockProvider.draw` (`src/cei_ivae/proxy/coupling.py`):

```python
return Z + E @ ((V * np.sqrt(np.maximum(w, 0))) @ V.T)
```

To decide: apply it and rerun the studies that use this arm (corrections, null, E04, E05, E06), or leave the arm out of the paper.

## Limits

Same seeds as the original study: this checks the code, not the result on new worlds (E01 does). Figures not redrawn. The anonymous archive will be made at the end, from the final code.

## Files

- `E21_report.pdf`: one-page report.
- `tables/`: the 17 rebuilt tables, same names as in `docs/signed_coupling`.
- `comparison.csv`: per table and group, how many numbers are identical, and the largest gap.
- `differences.csv`: every number that changes, published and rebuilt.
- `versions.txt`: exact package versions of the environment used.
- `lancer_e21.bat`, `comparer_e21.py`: commands of the run, and the comparison with the rule. `controle_draw.py`: check of the `draw` arm.
