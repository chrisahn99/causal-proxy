#!/usr/bin/env python
"""Add the ``oracle_xproj`` rows (PC on [E_lin(H | X), X]) to an already evaluated corpus.

    python scripts/add_xproj_baseline.py --out results/synth_ofat --workers 5
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from cei_ivae.synthetic.evaluate import Truth, xproj_baselines
from cei_ivae.failure_modes.datasets import DatasetSpec, load_dataset


def job(args):
    root, dataset_id, alphas = args
    card = json.loads((Path(root) / "datasets" / f"{dataset_id}.json").read_text())
    spec = DatasetSpec.from_dict(card["spec"])
    ds = load_dataset(spec)
    truth = Truth(spec.ground_truth).align(ds.observed)
    return [dict(dataset_id=dataset_id, dataset_name=card["name"], **r) for r in xproj_baselines(ds, truth, alphas)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    ev = Path(a.out) / "evaluation" / "baselines.csv"
    base = pd.read_csv(ev)
    base = base[base.method != "oracle_xproj"]
    jobs = [(a.out, d, sorted(g.alpha.unique())) for d, g in base.groupby("dataset_id")]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for rs in ex.map(job, jobs) for r in rs]
    pd.concat([base, pd.DataFrame(rows)], ignore_index=True).to_csv(ev, index=False)
    print(f"added {len(rows)} oracle_xproj rows -> {ev}")


if __name__ == "__main__":
    main()
