# Generic synthetic study: status and resume (2026-11-20, paused at 90/100 random datasets)

Done:
- Corpus (data/synthetic_study, 260 datasets), pipeline runs (OFAT 2560, random 400)
- OFAT evaluation, analysis, figures; findings report docs/report/synthetic_findings.pdf

In progress:
- Random-design evaluation, checkpointed per dataset in results/synth_random/evaluation/parts/
  (progress: results/synth_random/evaluation_progress.log). To resume after any stop, rerun the same command:

      OMP_NUM_THREADS=1 taskpolicy -b nice -n 19 ~/micromamba/envs/cei-ivae/bin/python -u \
          scripts/evaluate_synthetic.py --out results/synth_random --workers 3 --method-timeout 300

To look at partial results without computing anything: add `--collect-only` to that command.

Then:
1. PYTHONPATH=scripts ~/micromamba/envs/cei-ivae/bin/python scripts/analyze_synthetic_study.py
2. Update the "Random design (checkpoint: 90 of 100 datasets)" section of docs/report/synthetic_findings.tex with the results; recompile
