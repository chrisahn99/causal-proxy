#!/usr/bin/env python
"""Run, resume or inspect a sweep of the learned-confounder-proxy study (cei_ivae.proxy).

Examples
--------
    # how many jobs would this config launch?
    python scripts/proxy_sweep.py --config configs/proxy/smoke.yaml --dry-run

    # run it with 4 worker processes (resumes automatically if interrupted)
    python scripts/proxy_sweep.py --config configs/proxy/smoke.yaml --out results/proxy/smoke --workers 4

    # only the jobs whose id matches a regular expression (e.g. one world, one proxy kind)
    python scripts/proxy_sweep.py --config configs/proxy/rq2_leave_pair_out.yaml --out results/proxy/rq2 \\
        --match "_ivae_" --limit 5

    # assemble the finished parts into runs.csv without running anything
    python scripts/proxy_sweep.py --out results/proxy/smoke --collect

Guide: docs/PROXY_STUDY.md
"""

import argparse
import os

# one thread per worker process: parallelism comes from --workers
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from cei_ivae.proxy.sweep import collect, run_sweep  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="sweep YAML (configs/proxy/*.yaml)")
    ap.add_argument("--out", help="output directory (default: results/proxy/<config name>)")
    ap.add_argument("--workers", type=int, default=1, help="parallel worker processes")
    ap.add_argument("--limit", type=int, help="run at most this many (not yet done) jobs")
    ap.add_argument("--match", help="only jobs whose id matches this regular expression")
    ap.add_argument("--dry-run", action="store_true", help="count the jobs and exit")
    ap.add_argument("--collect", action="store_true", help="only concatenate finished parts into runs.csv")
    a = ap.parse_args()
    if a.collect:
        if not a.out:
            ap.error("--collect needs --out")
        collect(a.out)
        return
    if not a.config:
        ap.error("--config is required")
    import yaml
    from pathlib import Path
    name = yaml.safe_load(Path(a.config).read_text()).get("name", Path(a.config).stem)
    out = a.out or f"results/proxy/{name}"
    run_sweep(a.config, out, workers=a.workers, limit=a.limit, match=a.match, dry_run=a.dry_run)


if __name__ == "__main__":
    main()
