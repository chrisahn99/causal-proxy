# Generic synthetic study: status (2026-11-21)

Complete: corpus (260 datasets), pipeline runs (OFAT 2560, random 400), evaluation of both designs
(random design: 100/100, per-dataset checkpoints in results/synth_random/evaluation/parts/), analysis,
and the findings report docs/report/synthetic_findings.pdf.

To re-score a corpus (resumes from saved datasets):

    OMP_NUM_THREADS=1 taskpolicy -b nice -n 19 ~/micromamba/envs/cei-ivae/bin/python -u \
        scripts/evaluate_synthetic.py --out results/synth_random --workers 3 --method-timeout 300

Add `--collect-only` to assemble saved datasets without computing anything.
