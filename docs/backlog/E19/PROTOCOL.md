# E19 | Light Tunnel with the red input hidden

**Status** Exploratory transfer experiment, one physical system. Design fixed before the production sweep.
The team backlog specifies one hidden control, plain PC, full input, pair withheld and LRpS + GES.
The choice of chamber, mask, subsample and primary contrast below is specific to this implementation.

## Question and prediction

When the same two variables enter the encoder and the conditional independence test, conditioning on
their proxy can introduce false links. Withholding the tested pair may instead leave residual confounding.
The primary comparison is GCM-PC with PCA exact leave-pair-out minus GCM-PC with full-input PCA.
We predict fewer false links among other nonedges (negative delta O_linked_share).
A nonnegative difference contradicts this prediction here. A positive delta C_linked_share or
a fall in T_recall indicates a trade-off. Report all differences including zero and adverse signs.
A higher skeleton F1 is a separate outcome. No threshold, edge or component is tuned to the reference.

## Data and target

- Gamella, Peters and Buehlmann (2025), [Causal chambers](https://doi.org/10.1038/s42256-024-00964-x).
  [Dataset and license](https://github.com/juangamella/causal-chamber/tree/main/datasets/lt_interventions_standard_v1)
  (CC BY 4.0). [Physical graph](https://github.com/juangamella/causal-chamber-package/blob/087725404b9bad99df3160a2b3bd7da250f44fe3/causalchamber/ground_truth/adjacencies/adjacency_lt_standard.csv).
- Reuse the reference regime of the earlier P02 pilot. No pooling with shifted regimes.
  From 10,000 rows take 1,000 without replacement using NumPy default_rng(1901), sorted by row.
  This matches the nonlinear E09 sample size and bounds GCM cost. All methods use the identical rows.
  No jitter. Only the 20 varying nodes of the published 38-node graph are retained.
- Hide red, the first RGB input in the reference, with seven sensor children. Its measured value
  is used for diagnostics, scoring and the oracle only. Learned encoders know q=1.
  The observed CSV contains 19 graph variables and a sample identifier. No auxiliary context.
- Score the 32 direct undirected links of the induced graph, 21 nonadjacent pairs with a shared
  hidden parent, and 118 other nonedges. Use n_pairs_C and the actual graph as the source for these
  counts. The generic transfer loader has a placeholder hidden_children=1 unrelated to the seven children.
  Bidirected links are not counted as true direct links.

## Comparisons

Run PC at alpha 0.01 and depth 3 with both GCM (RFF) and Fisher-z for six arms.
Use plain PC, oracle PC, PCA full and exact pair withheld, VAE full and five-block pair withheld.
VAE blocks may withhold additional columns. Use model seed 0. LRpS + GES is run once with its own
score and the penalties in E14. This yields 6 jobs and 13 rows. Only native proxies are evaluated.
The variance correction in E14 is omitted to isolate encoder input. No reflection or signed-coupling
identification is claimed from these comparisons.

## Reproduction

From a checkout with the project dependencies installed, run the following commands in order.

```sh
python scripts/e19.py preparer
python scripts/e19.py lancer --workers 4
```

The first command verifies the two source hashes and prepares the mask. Append --offline to reuse a
local cache in data/raw/E19. The second command also prepares inputs and resumes existing parts with
matching protocol fingerprints. Avoid concurrent launches to the same output folder.
Use `python scripts/e19.py etat` for progress, or `python scripts/e19.py rapport` to rebuild the
tables from completed jobs. Run `python -m pytest -q tests/test_e19.py` after preparation with
PYTHONPATH=src. The smoke test uses random values, depth 0 and one epoch in a temporary directory.

- Raw outputs, errors, checkpoints and per-job graphs stay in results/backlog/E19.
- scores.csv contains every method. contrasts.csv reports left minus right in each test.
  The 12 contrasts include the two encoder variants against plain PC and against one another.
  Positive F1 and recall differences are improvements. Negative C and O differences are improvements.
  Read span_r2_pair and leakage separately from graph accuracy.
- Keep manifest.json with the tables. Add NOTE.md after interpreting the real results.
  Report the commit, the one source graph, failed jobs, and the primary and secondary outcomes.
  Do not commit raw measurements.

There is one physical graph. Neither 1,000 rows, 171 pairs nor 13 scores are independent graph replicates.
Sensor quantization, imperfect physical reference, nonlinear effects, correlated errors, limited data
and the encoder's ability to recover red can all affect this comparison. The oracle can also fail.
This experiment cannot establish generalization across devices or isolate the sign mechanism by itself.
