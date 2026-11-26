#!/usr/bin/env python
"""Corpus of generic synthetic datasets (cei_ivae.synthetic) for the failure-mode study.

Two families:

* ``ofat``   one-factor-at-a-time around a baseline SCM. Each factor of the generator is moved
             alone to each of its levels, with ``--replicates`` seeds (= different random graphs)
             per level. For a given seed, levels that do not change the graph (mechanism, noise,
             noise share, hidden strength, environments) share the same DAG: they are *paired*.
* ``rand``   ``--n-random`` datasets with *every* factor drawn at random (interactions, and a
             training set for "which no-truth signals predict failure?").

Output (``--out``)::

    <name>.csv / <name>.yaml        observed table (X01.., env, env_coarse, batch) + sidecar
    truth/<name>_truth.npz          full DAG, hidden nodes (indices, values), environments,
                                    latent projection (D, B), MAG skeleton, generator config
    design.csv                      one row per dataset: family, factor, level, config, descriptors

Example
-------
    python scripts/make_synthetic_study.py --out data/synthetic_study --replicates 4 --n-random 100
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cei_ivae.synthetic import SCMConfig, describe, generate

BASELINE = SCMConfig()

# factor -> {level label: overrides}; the baseline level of every factor is implied
OFAT = {
    "n_samples":       {str(v): dict(n_samples=v) for v in (500, 1000, 10000)},
    "n_observed":      {str(v): dict(n_observed=v) for v in (8, 30, 50)},
    "n_hidden":        {str(v): dict(n_hidden=v) for v in (1, 2, 5)},
    "hidden_children": {str(v): dict(hidden_children=v) for v in (2, 8)},
    "expected_degree": {str(v): dict(expected_degree=v) for v in (1.0, 4.0)},
    "graph":           {"sf": dict(graph="sf")},
    "masking":         {m: dict(masking=m) for m in ("random", "source", "mediator", "hub")},
    "mechanism":       {m: dict(mechanism=m) for m in ("additive", "mlp", "nonadditive", "pnl")},
    "noise":           {m: dict(noise=m) for m in ("laplace", "student3", "uniform")},
    "noise_frac":      {str(v): dict(noise_frac=v) for v in (0.2, 0.8)},
    "heteroscedastic": {"yes": dict(heteroscedastic=True)},
    "hidden_strength": {str(v): dict(hidden_strength=v) for v in (0.25, 0.5, 2.0)},
    "n_envs":          {str(v): dict(n_envs=v) for v in (2, 5, 20)},
    "env_strength":    {s: dict(env_strength=s) for s in ("none", "weak", "strong")},
    "env_target":      {t: dict(env_target=t) for t in ("observed", "all")},
}


def random_config(rng: np.random.Generator) -> SCMConfig:
    p = int(rng.choice([6, 8, 10, 15, 20, 30, 50]))
    return SCMConfig(
        n_samples=int(np.round(np.exp(rng.uniform(np.log(300), np.log(10000))), -1)),
        n_observed=p, n_hidden=int(rng.integers(1, 6)),
        masking=str(rng.choice(["confounder", "random", "source", "mediator", "hub"],
                               p=[0.4, 0.15, 0.15, 0.15, 0.15])),
        hidden_children=int(rng.integers(2, max(3, int(0.6 * p)) + 1)),
        graph=str(rng.choice(["er", "sf"])), expected_degree=float(np.round(rng.uniform(0.5, 4.0), 2)),
        mechanism=str(rng.choice(["linear", "additive", "mlp", "nonadditive", "pnl"], p=[0.4, 0.15, 0.15, 0.15, 0.15])),
        noise=str(rng.choice(["gaussian", "laplace", "student3", "uniform"], p=[0.55, 0.15, 0.15, 0.15])),
        noise_frac=float(np.round(rng.uniform(0.1, 0.9), 2)), heteroscedastic=bool(rng.random() < 0.2),
        hidden_strength=float(np.round(np.exp(rng.uniform(np.log(0.25), np.log(2.0))), 3)),
        n_envs=int(rng.choice([2, 3, 5, 10, 20])),
        env_strength=str(rng.choice(["none", "weak", "medium", "strong"], p=[0.1, 0.2, 0.4, 0.3])),
        env_target=str(rng.choice(["hidden", "observed", "all", "none"], p=[0.6, 0.15, 0.15, 0.1])),
    )


def write(out: Path, name: str, cfg: SCMConfig, seed: int, meta: dict) -> dict:
    ds = generate(cfg, seed)
    ds.save(out, name)
    sidecar = dict(name=name, id_column="sample_id", observed_prefix="X",
                   aux_candidates=["env", "env_coarse", "batch"],
                   ground_truth=f"truth/{name}_truth.npz", notes=json.dumps({**meta, "seed": seed}))
    (out / f"{name}.yaml").write_text(yaml.safe_dump(sidecar, sort_keys=False))
    row = dict(name=name, **meta, seed=seed, **cfg.to_dict(), **describe(ds))
    row["weight_range"] = str(row["weight_range"])
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/synthetic_study")
    ap.add_argument("--replicates", type=int, default=4)
    ap.add_argument("--replicate-start", type=int, default=0)
    ap.add_argument("--n-random", type=int, default=100)
    ap.add_argument("--random-seed", type=int, default=2026)
    ap.add_argument("--append-design", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in range(a.replicate_start, a.replicate_start + a.replicates):
        rows.append(write(out, f"ofat__baseline__base__r{r}", BASELINE, r,
                          dict(family="ofat", factor="baseline", level="base")))
        for factor, levels in OFAT.items():
            for level, over in levels.items():
                rows.append(write(out, f"ofat__{factor}__{level}__r{r}", replace(BASELINE, **over), r,
                                  dict(family="ofat", factor=factor, level=level)))
    rng = np.random.default_rng(a.random_seed)
    for i in range(a.n_random):
        rows.append(write(out, f"rand__{i:03d}", random_config(rng), 1000 + i,
                          dict(family="random", factor="random", level=str(i))))
    design = pd.DataFrame(rows)
    if a.append_design and (out / "design.csv").exists():
        old = pd.read_csv(out / "design.csv")
        design = pd.concat([old[~old.name.isin(design.name)], design], ignore_index=True)
    design.to_csv(out / "design.csv", index=False)
    print(f"wrote {len(rows)} datasets to {out}")


if __name__ == "__main__":
    main()
