#!/usr/bin/env python
"""Synthetic corpus for the failure-mode study: many regimes, each with a known ground truth.

Two families of datasets are written:

* ``ofat``   one-factor-at-a-time around a baseline regime. Every factor of the
             data-generating process listed on the kick-off deck (slide 11: n, p,
             noise, non-linearity, density, confounder strength, number / reach of
             hidden factors, informativeness of u, number of environments) is moved
             alone, with ``--replicates`` seeds per level. The same seed gives the
             same DAG and H-map when the factor does not change the number of
             random draws made before the DAG (noise level / distribution,
             confounder strength, informativeness of u, number of segments,
             mechanisms, output): those levels are *paired*. Factors that change
             n, p, the number / reach of hidden factors or the density draw a
             different graph.
* ``random`` ``--n-random`` datasets whose factors are all drawn at random from wide
             ranges: interactions between factors, and a training set for
             "which signals predict a bad graph?".

Output (``--out``)::

    <name>.csv / <name>.yaml        observed table + sidecar (u-candidates, ground-truth npz)
    truth/<name>_ground_truth.npz   hidden H, true DAG, H -> microbe map, segments
    design.csv                      one row per dataset: family, factor, level, every generator argument

Example
-------
    python synthetic_microbiome/scripts/make_failure_corpus.py --out synthetic_microbiome/data/failure_corpus --replicates 3 --n-random 100
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # synthetic_microbiome/ (package smb)

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cei_ivae.data import make_toy_microbiome

BASELINE = dict(n_samples=3000, n_microbes=10, n_hidden=3, hidden_children=5, expected_degree=1.0,
                noise_std=0.3, hidden_strength=1.0, var_range=(0.1, 5.0), modulate_mean=True,
                n_age_groups=5, mechanism="linear", hidden_mechanism="linear", noise_dist="gaussian",
                output="continuous")

# factor -> {level label: generator overrides}. The baseline level of each factor is implied.
OFAT = {
    "n_samples":       {str(v): dict(n_samples=v) for v in (300, 1000, 10000)},
    "n_microbes":      {str(v): dict(n_microbes=v) for v in (6, 20, 40)},
    "noise_std":       {str(v): dict(noise_std=v) for v in (0.1, 0.8, 1.5)},
    "expected_degree": {str(v): dict(expected_degree=v) for v in (0.5, 2.0, 3.0)},
    "hidden_strength": {str(v): dict(hidden_strength=v) for v in (0.25, 0.5, 2.0)},
    "n_hidden":        {str(v): dict(n_hidden=v) for v in (1, 2, 5)},
    "hidden_children": {str(v): dict(hidden_children=v) for v in (2, 3, 8)},
    "aux_informativeness": {
        "none":   dict(var_range=(1.0, 1.0), modulate_mean=False),   # u carries no information on H
        "weak":   dict(var_range=(0.7, 1.4), modulate_mean=False),
        "medium": dict(var_range=(0.3, 3.0)),
        "strong": dict(var_range=(0.01, 20.0)),
    },
    "n_segments":      {str(2 * g): dict(n_age_groups=g) for g in (1, 2, 10)},   # x 2 diets
    "mechanism":       {"nonlinear": dict(mechanism="nonlinear")},
    "hidden_mechanism": {"nonlinear": dict(hidden_mechanism="nonlinear")},
    "noise_dist":      {"laplace": dict(noise_dist="laplace"), "student3": dict(noise_dist="student3")},
    "output":          {"compositional": dict(output="compositional")},
}

CLR = [{"name": "clr", "pseudocount": 0.5}, {"name": "standardize"}]


def random_regime(rng: np.random.Generator) -> dict:
    """Draw every factor at random (wide, plausible ranges)."""
    p = int(rng.choice([6, 8, 10, 15, 20, 30]))
    n_hidden = int(rng.integers(1, 6))
    lo = float(np.exp(rng.uniform(np.log(0.01), np.log(1.0))))
    hi = float(np.exp(rng.uniform(np.log(1.0), np.log(20.0))))
    return dict(
        n_samples=int(np.round(np.exp(rng.uniform(np.log(300), np.log(10000))), -1)),
        n_microbes=p, n_hidden=n_hidden,
        hidden_children=int(rng.integers(2, max(3, int(0.8 * p)) + 1)),
        expected_degree=float(np.round(rng.uniform(0.5, 3.0), 2)),
        noise_std=float(np.round(np.exp(rng.uniform(np.log(0.1), np.log(1.5))), 3)),
        hidden_strength=float(np.round(np.exp(rng.uniform(np.log(0.25), np.log(2.0))), 3)),
        var_range=(round(lo, 4), round(hi, 4)), modulate_mean=bool(rng.random() < 0.7),
        n_age_groups=int(rng.choice([1, 2, 3, 5, 8, 10])),
        mechanism=str(rng.choice(["linear", "nonlinear"], p=[0.7, 0.3])),
        hidden_mechanism=str(rng.choice(["linear", "nonlinear"], p=[0.7, 0.3])),
        noise_dist=str(rng.choice(["gaussian", "laplace", "student3"], p=[0.6, 0.2, 0.2])),
        output=str(rng.choice(["continuous", "compositional"], p=[0.85, 0.15])),
    )


def write_dataset(out: Path, name: str, kw: dict, seed: int, meta: dict) -> dict:
    kw = dict(kw)
    kw["hidden_children"] = min(kw["hidden_children"], kw["n_microbes"])
    toy = make_toy_microbiome(seed=seed, **kw)
    toy.df.to_csv(out / f"{name}.csv", index=False)
    toy.save(out / "truth", name)
    (out / "truth" / f"{name}.csv").unlink()
    sidecar = dict(name=name, id_column="sample_id", observed_prefix="taxon_",
                   aux_candidates=["age", "age_group", "diet", "sex"],
                   ground_truth=f"truth/{name}_ground_truth.npz",
                   notes=json.dumps({**meta, "seed": seed}))
    if kw.get("output") == "compositional":
        sidecar["preprocessing"] = CLR
    (out / f"{name}.yaml").write_text(yaml.safe_dump(sidecar, sort_keys=False))
    row = dict(name=name, **meta, seed=seed, **{k: (str(v) if isinstance(v, tuple) else v) for k, v in kw.items()})
    row.update(var_lo=kw["var_range"][0], var_hi=kw["var_range"][1],
               n_segments=kw["n_age_groups"] * 2, n_true_edges=int(toy.adj_microbes.sum()),
               n_confounded_pairs=len(toy.spurious_pairs()))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="synthetic_microbiome/data/failure_corpus")
    p.add_argument("--replicates", type=int, default=3, help="seeds per OFAT level")
    p.add_argument("--n-random", type=int, default=100, help="datasets of the random design")
    p.add_argument("--random-seed", type=int, default=2026)
    p.add_argument("--replicate-start", type=int, default=0,
                   help="first OFAT replicate index (to add replicates to an existing corpus)")
    p.add_argument("--append-design", action="store_true",
                   help="merge with an existing design.csv instead of overwriting it")
    a = p.parse_args()

    out = Path(a.out)
    (out / "truth").mkdir(parents=True, exist_ok=True)
    rows = []
    for r in range(a.replicate_start, a.replicate_start + a.replicates):
        rows.append(write_dataset(out, f"ofat__baseline__base__r{r}", BASELINE, r,
                                  dict(family="ofat", factor="baseline", level="base")))
        for factor, levels in OFAT.items():
            for level, over in levels.items():
                rows.append(write_dataset(out, f"ofat__{factor}__{level}__r{r}", {**BASELINE, **over}, r,
                                          dict(family="ofat", factor=factor, level=level)))
    rng = np.random.default_rng(a.random_seed)
    for i in range(a.n_random):
        rows.append(write_dataset(out, f"rand__{i:03d}", random_regime(rng), 1000 + i,
                                  dict(family="random", factor="random", level=str(i))))
    design = pd.DataFrame(rows)
    if a.append_design and (out / "design.csv").exists():
        old = pd.read_csv(out / "design.csv")
        design = pd.concat([old[~old.name.isin(design.name)], design], ignore_index=True)
    design.to_csv(out / "design.csv", index=False)
    print(f"wrote {len(rows)} datasets to {out} (design: {out / 'design.csv'})")


if __name__ == "__main__":
    main()
