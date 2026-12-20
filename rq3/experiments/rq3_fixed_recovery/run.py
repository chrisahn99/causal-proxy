"""Run training and evaluation, or recompute tables from the supplied data."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(*args):
    command = [sys.executable, "-B", *map(str, args)]
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=HERE, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "work")
    parser.add_argument("--cache", type=Path, default=HERE / "cache")
    parser.add_argument("--archive", type=Path, help="Optional original RQ3 tar, for the historical arm")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--from-cache", action="store_true", help="Skip training, reuse 48 saved NPZs")
    parser.add_argument("--tables-only", action="store_true", help="Rebuild summaries from full CSVs")
    parser.add_argument("--crosscheck", action="store_true", help="Use original SVD code (needs SciPy)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.tables_only and (args.crosscheck or args.from_cache or args.archive):
        parser.error("--tables-only takes only the folder of CSVs via --out")
    out, cache = args.out.resolve(), args.cache.resolve()
    if out == (HERE / "reference").resolve():
        parser.error("Choose an output folder separate from the reference tables")
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ["PYTHONHASHSEED"] = "0"
    run("-m", "unittest", "-v")
    workers = ["--workers", args.workers]
    extra = []
    both = (out / "archive" / "graphs.csv").is_file() if args.tables_only else bool(args.archive)
    if not args.tables_only:
        if not args.from_cache:
            run("train.py", cache, *workers)
        run("evaluate.py", "fresh", cache, out, *workers)
        if args.crosscheck:
            run("crosscheck.py", cache, out, *workers)
        if both:
            archive = args.archive.resolve()
            run("evaluate.py", "archive", archive, out, *workers)
            run("replay.py", archive, out)
            extra = ["--archive", archive]
    run("summarize.py", out, "--sources", "fresh", *(["archive"] if both else []))
    cached = [] if args.tables_only else ["--cache", cache]
    for script in ("twin.py", "coupling.py"):
        run(script, out, *cached, *workers)
    for script in ("weight.py", "fixed.py"):
        run(script, out, *cached, *extra, *workers)
    print("Complete:", out)


if __name__ == "__main__":
    main()
