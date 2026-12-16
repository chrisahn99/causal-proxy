"""Local CI size and power checks on matched Gaussian synthetic forks."""

import argparse
import csv
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from skeleton import ALPHA, PRIMARY, ci_test, views


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=5000)
    parser.add_argument("--method", choices=("fisher", "rankZ", "kci"), required=True)
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args()
    if args.reps <= 0:
        parser.error("--reps must be positive")
    rng = np.random.default_rng(args.seed)
    # A separate reference sample fixes affine scaling for all trials.
    reference = rng.normal(size=(500, 3))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    hits = Counter()
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=args.out.parent,
                                     prefix=f".{args.out.stem}-", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("seed", "method", "n", "rep", "beta", "transform", "p", "reject"))
            for rep in range(args.reps):
                h = rng.normal(size=(300, 3))
                e1, e2 = rng.normal(size=(2, 300))
                x1 = h[:, 0] + e1
                all_views = views(h, reference)
                for beta in (0., .15, .4):
                    x2 = h[:, 0] + h[:, 1] + beta * x1 + e2
                    x = np.column_stack((x1, x2))
                    for label in ("native", "rotation", "monotone_0.5", PRIMARY):
                        p = ci_test(x, all_views[label], args.method)(0, 1, ())[0]
                        reject = int(p < ALPHA)
                        hits[beta, label] += reject
                        writer.writerow((args.seed, args.method, len(x), rep, beta, label, p, reject))
        os.replace(temporary, args.out)
    finally:
        temporary.unlink(missing_ok=True)

    summary = args.out.with_name(f"{args.out.stem}_summary.csv")
    with summary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("method", "beta", "transform", "reps", "reject_rate", "wilson_low", "wilson_high"))
        for (beta, label), count in sorted(hits.items()):
            n, z = args.reps, 1.959963984540054
            rate = count / n
            center = rate + z*z / (2*n)
            width = z * np.sqrt((rate*(1-rate) + z*z/(4*n)) / n)
            denominator = 1 + z*z/n
            writer.writerow((args.method, beta, label, n, rate,
                             max(0., (center - width) / denominator), min(1., (center + width) / denominator)))


if __name__ == "__main__":
    main()
