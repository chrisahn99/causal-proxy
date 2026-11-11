"""Write a graph-corpus manifest for the external datasets in data/external/.

Every column is declared as observed (no auto-detection), no u-candidates,
standardize only (these data are not compositional), ground truth referenced.
"""
import os
from pathlib import Path

import pandas as pd
import yaml

DATA_ROOT = Path("data/external")
MANIFEST = Path("configs/datasets/external_xavier.yaml")


def relative(path):
    return os.path.relpath(path, MANIFEST.parent).replace("\\", "/")


def main():
    entries = []
    for folder in sorted(p for p in DATA_ROOT.iterdir() if p.is_dir()):
        data_path = folder / "data.csv"
        truth_path = folder / "truth_adjacency.csv"
        if not data_path.exists():
            continue
        columns = list(pd.read_csv(data_path, nrows=1).columns)
        entries.append({
            "name": folder.name,
            "path": relative(data_path),
            "observed": columns,
            "aux_candidates": [],
            "preprocessing": [{"name": "standardize"}],
            "ground_truth": relative(truth_path),
            "notes": "external benchmark, no auxiliary variable available",
        })
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST, "w", encoding="utf-8") as handle:
        yaml.safe_dump({"datasets": entries}, handle, sort_keys=False, allow_unicode=False)
    print(f"wrote {MANIFEST} with {len(entries)} datasets")


if __name__ == "__main__":
    main()