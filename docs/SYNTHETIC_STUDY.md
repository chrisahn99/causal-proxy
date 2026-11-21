# Generic synthetic study: failure modes of iVAE-based causal discovery

This is the synthetic axis of the failure-mode question. Generic SCMs with controlled masking, mechanisms,
noise and environments. Run the pipeline "iVAE → PC on [ẑ, x]" on them and compare it with naive PC, FCI and
oracles.

The earlier microbiome-inspired study is archived in [`synthetic_microbiome/`](../synthetic_microbiome/README.md).

- **Methods note** (generation, truths, metrics; for students):
  [`docs/report/synthetic_methods.pdf`](report/synthetic_methods.pdf)
- **Findings report:** [`docs/report/synthetic_findings.pdf`](report/synthetic_findings.pdf)
- **Figures and tables:** [`docs/synthetic_study/`](synthetic_study/)

## Main findings (160 one-factor-at-a-time datasets, 2 560 pipeline runs)

| method | skeleton F1 | recall | confounded pairs linked |
|---|---|---|---|
| naive PC on x | 0.66 | 0.91 | 0.67 |
| FCI on x | 0.67 | 0.91 | 0.66 |
| **pipeline (u = env, k = 3)** | **0.55** | **0.56** | **0.38** |
| PC on [best linear f(x) for H, x] | 0.63 | 0.77 | 0.54 |
| PC on [H + noise (r = 0.95), x] | 0.81 | 0.89 | 0.20 |
| PC on [H, x] | 0.90 | 0.88 | 0.03 |

1. **The pipeline is worse than naive PC almost everywhere.** It beats naive PC on 23 of 160 datasets. The
   only regime where it catches up is n = 10 000.
2. **It thins the graph rather than deconfounding it.** It keeps 62 % of the true edges and 57 % of the
   confounded links that naive PC finds. PC with the true H keeps 97 % and 5 %.
3. **Fidelity is not usefulness.** A latent block computed from x hurts PC even when it recovers H well. The
   best linear function of x for H stays below naive PC. An independent-noise proxy of the same fidelity does
   much better. This is a property of conditioning on functions of x, not of the encoder.
4. **u is not the lever.** Latent recovery (MCC) follows the linear recoverability ceiling R²(H | x). The
   environment strength, count and target barely move it. With u = env vs no u, MCC is 0.46 vs 0.42 and F1 is
   unchanged.
5. **Non-linear mechanisms** break the Fisher-z test itself: under additive mechanisms, even the oracle PC on
   [H, x] drops to F1 0.59.
6. **k by ELBO** (≈ 4.7 latents) improves MCC but lowers F1 (0.46).

**Random design** (all factors drawn at once, 100 datasets). The same picture holds. Pipeline F1 is 0.52,
against 0.63 for naive PC and 0.66 for FCI. It wins on 25 % of datasets. u makes no difference (+0.01,
p = 0.57). PC with the true H reaches only 0.70, because non-linear mechanisms and mediator/hub masking
often occur together. The pipeline beats naive PC mostly where naive PC is poor (F1 < 0.5: wins on 59 %;
F1 ≥ 0.75: never). This is a lead to confirm, not yet a result. FCI hit its 5-minute limit on 9 of the
100 datasets.

## Code

| what | where |
|---|---|
| DAGs, masking, latent projection, MAG skeleton, d-separation | `src/cei_ivae/synthetic/graphs.py` |
| SCM generator (`SCMConfig`, `generate`, `describe`) | `src/cei_ivae/synthetic/scm.py` |
| truth alignment, graph and latent scores, baselines | `src/cei_ivae/synthetic/evaluate.py` |
| corpus builder (OFAT + random design) | `scripts/make_synthetic_study.py` |
| dataset-split parallel launcher | `scripts/run_corpus_parallel.py` |
| evaluation of a corpus | `scripts/evaluate_synthetic.py` |
| add the `oracle_xproj` baseline to an evaluated corpus | `scripts/add_xproj_baseline.py` |
| tables and figures | `scripts/analyze_synthetic_study.py` |
| methods-note figures | `scripts/make_synthetic_methods_figures.py` |
| grids | `configs/grids/synth_ofat.yaml`, `configs/grids/synth_random.yaml` |
| tests | `tests/test_synthetic.py` |

## Reproduce

All steps are single-threaded and niced. `--workers` sets how many cores are used.

```bash
PY=~/micromamba/envs/cei-ivae/bin/python
$PY scripts/make_synthetic_study.py                                   # -> data/synthetic_study (260 datasets)
$PY scripts/run_corpus_parallel.py --data data/synthetic_study --pattern "ofat__*.csv" \
    --grid configs/grids/synth_ofat.yaml --out results/synth_ofat --workers 5
$PY scripts/run_corpus_parallel.py --data data/synthetic_study --pattern "rand__*.csv" \
    --grid configs/grids/synth_random.yaml --out results/synth_random --workers 5
OMP_NUM_THREADS=1 $PY scripts/evaluate_synthetic.py --out results/synth_ofat --workers 5
OMP_NUM_THREADS=1 $PY scripts/evaluate_synthetic.py --out results/synth_random --workers 5
PYTHONPATH=scripts $PY scripts/analyze_synthetic_study.py              # -> docs/synthetic_study
$PY scripts/make_synthetic_methods_figures.py
cd docs/report && latexmk -pdf synthetic_methods.tex synthetic_findings.tex
```

`evaluate_synthetic.py` now includes the `oracle_xproj` baseline. `add_xproj_baseline.py` is only needed for
corpora evaluated before it existed.
