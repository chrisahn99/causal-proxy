#!/usr/bin/env python
"""Score every run of a graph corpus built on generic synthetic data (cei_ivae.synthetic).

Writes ``<corpus>/evaluation/runs.csv`` (one row per run: ledger columns, graph scores against the
latent projection / observed DAG / MAG, latent scores against the masked nodes, no-truth signals)
and ``<corpus>/evaluation/baselines.csv`` (naive PC, FCI, oracles, per dataset and alpha).

Each finished dataset is saved in ``<corpus>/evaluation/parts/``; rerunning the same command resumes
from there. A reference method that runs longer than ``--method-timeout`` seconds on a dataset is
recorded as a timeout (no scores) instead of blocking the run.

Example
-------
    python scripts/evaluate_synthetic.py --out results/synth_ofat --workers 5
"""

import argparse
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from cei_ivae.synthetic.evaluate import evaluate_corpus
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="corpus directory")
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--no-fci", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--method-timeout", type=float, default=900,
                    help="seconds per reference method and dataset (0 = no limit); slower ones are marked timeout")
    ap.add_argument("--no-checkpoint", action="store_true",
                    help="do not save/resume per-dataset results in <corpus>/evaluation/parts")
    ap.add_argument("--collect-only", action="store_true",
                    help="only assemble the datasets already saved in <corpus>/evaluation/parts (partial results)")
    a = ap.parse_args()
    d = Path(a.out) / "evaluation"
    d.mkdir(exist_ok=True)
    runs, base = evaluate_corpus(a.out, with_baselines=not a.no_baselines, with_fci=not a.no_fci,
                                 workers=a.workers, method_timeout=a.method_timeout or None,
                                 checkpoint_dir=None if a.no_checkpoint else d / "parts",
                                 collect_only=a.collect_only)
    runs.to_csv(d / "runs.csv", index=False)
    base.to_csv(d / "baselines.csv", index=False)
    print(f"{len(runs)} runs, {len(base)} baseline rows -> {d}")


if __name__ == "__main__":
    main()
