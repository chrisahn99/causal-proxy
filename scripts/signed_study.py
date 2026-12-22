"""Run (or resume) one part of the signed-coupling study. See docs/SIGNED_COUPLING.md.

    python scripts/signed_study.py --config configs/signed_coupling/signed.yaml --out results/signed/signed --workers 8
    ... --seeds 2100-2103        # only these data seeds, e.g. to split a run between people
"""
import argparse
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")

from cei_ivae.proxy.signed_study import run_study


def parse_seeds(txt):
    if txt is None:
        return None
    out = []
    for part in txt.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", help="e.g. 2100-2103 or 2100,2105")
    a = ap.parse_args()
    sys.exit(1 if run_study(a.config, a.out, a.workers, parse_seeds(a.seeds)) else 0)
