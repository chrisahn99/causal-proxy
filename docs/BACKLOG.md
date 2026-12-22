# Experiment backlog for the IJCAI 2027 submission

Written on 22 Dec 2026, after the decision study (`docs/SIGNED_COUPLING.md`). Paper deadline: 11 Jan 2027 (AoE), abstract
4 Jan. Pick a task by writing your name in the shared tracker (`IJCAI2027_task_tracker.xlsx`), then work from this page.

## Rules that keep the tasks independent

- **No task reads the result of another.** Each has its own config, its own output folder and, except where the table says
  otherwise, its own seeds. Tasks can run in any order, on any machine.
- **One task = one folder:** raw output in `results/backlog/<ID>/` (gitignored), tables in `docs/backlog/<ID>/`.
- **Do not edit a config** once its task has started. To change something, copy it under a new name.
- **Every run resumes:** launch the same command again after a stop. `--workers` should be your number of cores minus 2.
- **Deliver:** the tables, plus `docs/backlog/<ID>/NOTE.md` with the answer in three lines, the number of worlds, the
  failures, and the commit you ran. Report the result whatever it says.
- Suggested freeze for results: 5 Jan, so that a week is left for writing. Drop what is not finished.

## Commands to summarise a task

```bash
# studies run with signed_study.py (add --split c n, or degree, or graph, when a task has several cells)
PYTHONPATH=src python scripts/signed_report.py --root results/backlog/E04a --out docs/backlog/E04a --split c n
# sweeps run with proxy_sweep.py
PYTHONPATH=src python scripts/proxy_summary.py --out results/backlog/E08a \
    --by n_eval learner ci_test proxy correction --metrics skel_f1 T_recall C_linked O_linked
```

`--split` for each study: E01 none; E02 `n`; E03 `graph degree`; E04a, E04b `c n`; E05 `degree`; E06 none; E07, E16, E17 `c`;
E18 `degree`; E20 none. In the sweep tables, correction `naive` is "+ variance" and `posterior` is "calibrated".

## Tasks

Times are for 8 workers on a recent laptop. They are extrapolated from one seed run on 22 Dec, except E01, E06, E07 and
E20 (from the decision study), E10 (from the December pilots) and E21 (a guess).

| ID | Task | Priority | Time | Paper slot |
|---|---|---|---|---|
| E01 | Repeat the reflection study on new seeds | Must | 15 min | Table 2, Fig. 1 |
| E02 | Reflection at small and large N | Should | 15 min | Section 7.1, appendix |
| E03 | Reflection on other graph families | Should | 20 min | Appendix, one sentence in 7.1 |
| E04a | Corrections across c and N, first half of the seeds | Must | 30 min | Fig. 3, Section 7.4 |
| E04b | Corrections across c and N, second half of the seeds | Must | 30 min | Fig. 3, Section 7.4 |
| E05 | Corrections against X-X density | Must | 10 min | Section 7.4 (Prop. 4) |
| E06 | Null simulations at c = 6 and 18 | Must | 40 min | Fig. 2 |
| E07 | Second measurement in nonlinear worlds | Must | 1 h | Section 7.5 |
| E08a | Regime table, linear, c = 4 | Must | 1 h | Table 3, column 1 |
| E08b | Regime table, linear, c = 10 | Must | 1 h | Table 3, column 2 |
| E08c | Regime table, linear, c = 18 | Must | 2.5 h | Table 3, column 3 |
| E09a | Regime table, nonlinear, c = 4 | Must | 15 min | Table 3, column 4 |
| E09b | Regime table, nonlinear, c = 10 | Must | 30 min | Table 3, column 5 |
| E09c | Regime table, nonlinear, c = 18 | Must | 40 min | Table 3, column 6 |
| E10 | Classical baselines: FCI, JCI-FCI, GES | Must | 4 h | Table 3, row 'no proxy' |
| E11 | CAM-UV baseline | Should | 10 min | Table 3, row 'no proxy' |
| E12 | Special case: noise independent of X | Should | 15 min | Section 4.2, appendix figure |
| E13 | Wrong number of latents | Should | 30 min | Appendix |
| E14 | Benchmarks B01 and G01 | Must | 40 min | Section 7.6 |
| E15 | Negative control: cross-fitting over rows | Optional | 5 min | Appendix, one sentence in 7.4 |
| E16 | Swap one pair at c = 4 and 18 | Should | 15 min | Section 7.2 |
| E17 | Unmodified encoders with matching scores | Must | 20 min | Section 7.1 |
| E18 | Withhold the neighbours too | Must | 5 min | Section 7.4 (Prop. 4) |
| E19 | Causal Chamber | Optional | Not estimated: needs code | Section 7.6 |
| E20 | Other training seeds of the encoders | Should | 40 min | Appendix |
| E21 | Rebuild everything from a clean clone | Must | 2 h of runs, plus reading | Reproducibility checklist, code archive |

### E01. Repeat the reflection study on new seeds

Does the 22 Dec result hold on 20 worlds nobody has seen? Report the verdict table as it comes, D2a included.

```bash
PYTHONPATH=src python scripts/signed_study.py --config configs/backlog/E01_reflection_confirm.yaml --out results/backlog/E01/signed --workers 8
```

### E02. Reflection at small and large N

Does the effect of the sign vanish or grow with N (300 and 20,000)?

```bash
PYTHONPATH=src python scripts/signed_study.py --config configs/backlog/E02_reflection_large_n.yaml --out results/backlog/E02/signed --workers 8
```

### E03. Reflection on other graph families

Tiered, hub and modular graphs; X-X degree 1 and 3.

```bash
PYTHONPATH=src python scripts/signed_study.py --config configs/backlog/E03_reflection_graphs.yaml --out results/backlog/E03/signed --workers 8
```

### E04a. Corrections across c and N, first half of the seeds

Does each correction keep its pattern (right for one input, wrong for the other) at c = 4, 10, 18 and N = 1,000, 5,000, 20,000? Seeds 2260-2265.

```bash
PYTHONPATH=src python scripts/signed_study.py --config configs/backlog/E04_corrections_grid.yaml --out results/backlog/E04a/corrections --workers 8 --seeds 2260-2265
```

### E04b. Corrections across c and N, second half of the seeds

Same as E04a on seeds 2266-2271. Reported on its own; the two halves are pooled when the figure is made.

```bash
PYTHONPATH=src python scripts/signed_study.py --config configs/backlog/E04_corrections_grid.yaml --out results/backlog/E04b/corrections --workers 8 --seeds 2266-2271
```

### E05. Corrections against X-X density

The calibrated rule should be exact at degree 0 and get worse as X-X edges are added (degree 0, 1, 3).

```bash
PYTHONPATH=src python scripts/signed_study.py --config configs/backlog/E05_corrections_density.yaml --out results/backlog/E05/corrections --workers 8
```

### E06. Null simulations at c = 6 and 18

Fills the missing points of Fig. 2: is the bias -1/(c-1) and +1/c? Is the test itself calibrated?

```bash
PYTHONPATH=src python scripts/signed_study.py --config configs/backlog/E06_null_calibration.yaml --out results/backlog/E06/null --workers 8
```

### E07. Second measurement in nonlinear worlds

MLP worlds, c = 4, 10, 18, Fisher-z and GCM. Does the gain survive a nonlinear test in every cell?

```bash
PYTHONPATH=src python scripts/signed_study.py --config configs/backlog/E07_second_view.yaml --out results/backlog/E07/second_view --workers 8
```

### E08a. Regime table, linear, c = 4

PC, PC given H, LRpS + GES and all learned proxies with every correction, N = 1,000 to 20,000, 20 worlds.

```bash
PYTHONPATH=src python scripts/proxy_sweep.py --config configs/backlog/E08_regime_linear.yaml --out results/backlog/E08a --workers 8 --match _c4_
```

### E08b. Regime table, linear, c = 10

Same as E08a at c = 10.

```bash
PYTHONPATH=src python scripts/proxy_sweep.py --config configs/backlog/E08_regime_linear.yaml --out results/backlog/E08b --workers 8 --match _c10_
```

### E08c. Regime table, linear, c = 18

Same as E08a at c = 18.

```bash
PYTHONPATH=src python scripts/proxy_sweep.py --config configs/backlog/E08_regime_linear.yaml --out results/backlog/E08c --workers 8 --match _c18_
```

### E09a. Regime table, nonlinear, c = 4

MLP worlds, GCM (Fisher-z as reference), N = 1,000, 20 worlds.

```bash
PYTHONPATH=src python scripts/proxy_sweep.py --config configs/backlog/E09_regime_mlp.yaml --out results/backlog/E09a --workers 8 --match _c4_
```

### E09b. Regime table, nonlinear, c = 10

Same as E09a at c = 10.

```bash
PYTHONPATH=src python scripts/proxy_sweep.py --config configs/backlog/E09_regime_mlp.yaml --out results/backlog/E09b --workers 8 --match _c10_
```

### E09c. Regime table, nonlinear, c = 18

Same as E09a at c = 18.

```bash
PYTHONPATH=src python scripts/proxy_sweep.py --config configs/backlog/E09_regime_mlp.yaml --out results/backlog/E09c --workers 8 --match _c18_
```

### E10. Classical baselines: FCI, JCI-FCI, GES

Linear worlds, c = 4 and 10, N = 1,000 and 5,000. Report runs that hit the 2-hour cap as 'did not finish'.

```bash
PYTHONPATH=src python scripts/proxy_sweep.py --config configs/backlog/E10_baselines_classical.yaml --out results/backlog/E10 --workers 8
```

### E11. CAM-UV baseline

Nonlinear worlds, c = 4, 10, 18, N = 1,000.

```bash
PYTHONPATH=src python scripts/proxy_sweep.py --config configs/backlog/E11_baseline_camuv.yaml --out results/backlog/E11 --workers 8
```

### E12. Special case: noise independent of X

False links against N at fixed recovery, with the closed-form threshold overlaid. Shows what is left when the coupling is zero.

```bash
PYTHONPATH=src python scripts/proxy_sweep.py --config configs/backlog/E12_zero_coupling_n.yaml --out results/backlog/E12 --workers 8
```

### E13. Wrong number of latents

k = q-1, q, q+2 with and without corrections, linear, c = 10.

```bash
PYTHONPATH=src python scripts/proxy_sweep.py --config configs/backlog/E13_wrong_k.yaml --out results/backlog/E13 --workers 8
```

### E14. Benchmarks B01 and G01

Root-masked benchmarks, Fisher-z and GCM. Group results by source graph. Get the data first: python scripts/prepare_benchmarks.py --ids B01 G01 --mask-k 1 2 --max-sets 3

```bash
PYTHONPATH=src python scripts/proxy_sweep.py --config configs/backlog/E14_transfer_benchmarks.yaml --out results/backlog/E14 --workers 8
```

### E15. Negative control: cross-fitting over rows

Splitting rows should not remove the full-input bias.

```bash
PYTHONPATH=src python scripts/proxy_sweep.py --config configs/backlog/E15_crossfit.yaml --out results/backlog/E15 --workers 8
```

### E16. Swap one pair at c = 4 and 18

At c = 10 a pair's own reflected tests explain most edge changes. Is that also true at c = 4 and 18?

```bash
PYTHONPATH=src python scripts/signed_study.py --config configs/backlog/E16_swap_other_c.yaml --out results/backlog/E16/swap --workers 8
```

### E17. Unmodified encoders with matching scores

Answers 'the reflection is artificial': trained encoders whose recovery and leakage match by chance. How different are their graphs?

```bash
PYTHONPATH=src python scripts/signed_study.py --config configs/backlog/E17_natural_pairs.yaml --out results/backlog/E17/natural --workers 8
```

### E18. Withhold the neighbours too

Test of Prop. 4: hiding the X-X neighbours, or the whole components, of the pair should repair the calibrated rule. Uses the true graph.

```bash
PYTHONPATH=src python scripts/signed_study.py --config configs/backlog/E18_withhold_neighbours.yaml --out results/backlog/E18/corrections --workers 8
```

### E19. Causal Chamber

Needs code: a loader for one chamber with one control input hidden. Compare PC, full input, pair withheld, LRpS + GES. Drop it if there is no result by 4 Jan.

To write: src/cei_ivae/benchmarks/chambers.py and configs/backlog/E19_chamber.yaml (copy E14)

### E20. Other training seeds of the encoders

The 22 Dec study trained each neural encoder once. Same worlds, model seed 1 (then 2).

```bash
PYTHONPATH=src python scripts/signed_study.py --config configs/backlog/E20_model_seeds.yaml --out results/backlog/E20/signed --workers 8
```

### E21. Rebuild everything from a clean clone

On another machine: install, run the tests, re-run the 22 Dec study, compare the tables, strip names and paths for the anonymous archive.

docs/SIGNED_COUPLING.md, Section 2 (commands)

## Seeds in use

| Seeds | Use |
|---|---|
| 0–19 | `core.yaml` and the sweeps E08–E13, E15 (the same worlds on purpose, so the columns of Table 3 are paired) |
| 1000–1009 | LRpS tuning. Never score on them |
| 2000–2001 | plumbing pilot. Never score on them |
| 2100–2111 | decision study of 22 Dec, and E20 |
| 2200–2411 | E01–E07 and E16–E18, one block each |
| 2340–2351 | one-pair swap of 22 Dec (2340 was the smoke test and is excluded) |

Every new config ran once for timing on 22 Dec (first seed; for E10 only its cheapest cell; for E14 the first 12 jobs),
except E01, E06, E07 and E20, which use code and cells already run in the decision study. Those outputs were discarded and,
except for the swap study, nobody looked at the scores.

## Relation to `core.yaml`

E08 to E11 replace the full core sweep for this paper. They keep its worlds and tuned penalties, and drop the rows the new
framing does not need (coordinate transforms, latents as nodes, several model seeds, GCM above N = 1000). `core.yaml` stays
frozen and unrun.
