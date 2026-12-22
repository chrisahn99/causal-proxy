"""Run a common-ground sweep on this machine, one data seed after the other.

After each seed, every method has been run on the same complete set of worlds, so you can stop at any time
(Ctrl-C) and still have a balanced, analysable result. Launch the same command again to continue: finished jobs
and finished learner runs are reused. Several people can share a sweep by taking different seeds and then copying
their ``parts/`` and ``adj/`` files into one folder.

    python scripts/common_ground/run_by_seed.py --config configs/common_ground/core.yaml --seeds 0-4 --workers 8
"""
import argparse
import os
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")          # one thread per worker: the workers already fill the CPUs

from cei_ivae.proxy.sweep import run_sweep


def parse_seeds(text):
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += range(int(lo), int(hi or lo) + 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", help="default: results/common_ground/<config name>")
    ap.add_argument("--seeds", default="0-19", help="e.g. 0-4 or 0,3,7-9")
    ap.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) - 2, 1))
    ap.add_argument("--max-hours", type=float, help="start no new seed after this many hours")
    a = ap.parse_args()
    out = a.out or f"results/common_ground/{Path(a.config).stem}"
    t0 = time.time()
    for s in parse_seeds(a.seeds):
        if a.max_hours and time.time() - t0 > a.max_hours * 3600:
            print(f"stopping before seed {s}: {a.max_hours} h budget used")
            break
        t = time.time()
        print(f"=== data seed {s}", flush=True)
        run_sweep(a.config, out, workers=a.workers, match=rf"_s{s}_")
        print(f"=== data seed {s} done in {(time.time() - t) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
