# E15: how the result will be read (written before E15 started)

`docs/BACKLOG.md` says "splitting rows should not remove the full-input bias" and sets no bar, so the bars are fixed here. They
are ours. Unit = world (20 per value of c). Intervals are 95 % world bootstraps, on paired worlds. "Full" = `insample`,
"split" = `crossfit` with 5 folds. Six cells: PCA and iVAE at c = 4, 10, 18.

**From the official sweep** (`configs/backlog/E15_crossfit.yaml`, unmodified)

- **X1, the false links stay.** False links (C + O) with split rows divided by false links with full input, ratio of world means:
  lower bound above 0.9.
- **X2, the graphs are as good, no better and no worse.** Interval of the F1 difference (split - full) inside [-0.05, +0.05].

**From the added checks** (`controls.py`, same worlds, not part of the config)

- **X3, the bias itself stays.** One fixed valid test per non-adjacent pair with a common confounder (`oracle_bank`), where the right
  answer is a partial correlation of 0. Mean |partial correlation|, split divided by full: lower bound above 0.9.
- **X4, the measure can see a real change.** Leave-pair-out changes the input of the encoder. The signed partial correlation must be
  higher (less overpayment) than with full input in at least 90 % of the worlds of each cell. If X4 fails, X3 says little.
- **X5, theory.** One confounder, c equal children, PCA: the mean signed partial correlation is within 0.005 of -1/(c-1) with split
  rows too, at N = 5,000. N = 300 is reported without a bar.

**Answer.** "Splitting rows does not remove the bias" if X1 and X3 hold in all six cells. X2 is reported next to it.

**Noise floor, no bar.** An iVAE trained again gives another proxy even with the same rows, and `crossfit` trains five. If an iVAE cell
moves, the move is compared with that of the same full-input iVAE trained from another seed (`ivae|full, seed 1`).
