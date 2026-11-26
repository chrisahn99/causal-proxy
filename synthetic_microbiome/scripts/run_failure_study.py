#!/usr/bin/env python
"""Run a grid on a folder of datasets with N parallel *single-threaded* workers.

Unlike ``run_graph_grid.py --shard`` (which splits by run id, so every worker
retrains the iVAEs shared by a dataset's configurations), this launcher splits by
**dataset**: each dataset is processed by exactly one worker and keeps its
training cache. Workers run with ``OMP_NUM_THREADS=1`` and ``nice`` so that the
machine stays usable.

Example
-------
    python synthetic_microbiome/scripts/run_failure_study.py --data synthetic_microbiome/data/failure_corpus --pattern 'ofat__*.csv' \
        --grid synthetic_microbiome/configs/failure_ofat.yaml --out synthetic_microbiome/results/failure_ofat --workers 4
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # synthetic_microbiome/ (package smb)

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="folder of datasets (csv + sidecar yaml)")
    p.add_argument("--pattern", default="*.csv")
    p.add_argument("--grid", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--nice", type=int, default=10)
    p.add_argument("--logs", default=None, help="log folder (default: <out>/logs)")
    a = p.parse_args()

    files = sorted(Path(a.data).glob(a.pattern))
    # heavier datasets first, spread round-robin so the workers finish together
    files.sort(key=lambda f: -f.stat().st_size)
    logs = Path(a.logs or Path(a.out) / "logs")
    logs.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "VECLIB_MAXIMUM_THREADS": "1", "PYTHONWARNINGS": "ignore"}
    script = Path(__file__).resolve().parents[2] / "scripts" / "run_graph_grid.py"
    procs = []
    for w in range(a.workers):
        chunk = [str(f) for f in files[w::a.workers]]
        if not chunk:
            continue
        cmd = ["nice", "-n", str(a.nice), sys.executable, str(script), "--data", *chunk,
               "--grid", a.grid, "--out", a.out]
        log = open(logs / f"worker{w}.log", "a")
        procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
        print(f"worker {w}: {len(chunk)} datasets -> {logs / f'worker{w}.log'}")
    codes = [pr.wait() for pr in procs]
    print("exit codes:", codes)
    sys.exit(max(codes) if codes else 0)


if __name__ == "__main__":
    main()
