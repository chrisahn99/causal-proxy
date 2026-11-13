#!/usr/bin/env python
"""Score every graph of a corpus against its ground truth (synthetic data only).

Writes ``<out>/evaluation/runs.csv`` (one row per run: ledger columns, graph and
latent scores, u-z signals, data descriptors) and ``<out>/evaluation/baselines.csv``
(naive PC on X and oracle PC on [X, H] for every dataset and alpha).
See :mod:`cei_ivae.failure_modes.evaluate` for the definitions.

Example
-------
    python scripts/evaluate_corpus.py --out results/failure_ofat
"""

import argparse
import warnings
from pathlib import Path

from cei_ivae.failure_modes.evaluate import evaluate_corpus

warnings.filterwarnings("ignore")


def main():
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="corpus directory")
    p.add_argument("--no-baselines", action="store_true")
    p.add_argument("--workers", type=int, default=1, help="parallel processes (one dataset each)")
    a = p.parse_args()
    runs, base = evaluate_corpus(a.out, with_baselines=not a.no_baselines, workers=a.workers)
    d = Path(a.out) / "evaluation"
    d.mkdir(exist_ok=True)
    runs.to_csv(d / "runs.csv", index=False)
    base.to_csv(d / "baselines.csv", index=False)
    print(f"{len(runs)} runs, {len(base)} baseline rows -> {d}")


if __name__ == "__main__":
    main()
