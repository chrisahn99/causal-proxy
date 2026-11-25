#!/usr/bin/env python
"""Analysis of the pipeline on full (unmasked) stress-test datasets: P03 (wind tunnel) and B09 (cyclic).

For every dataset: naive PC vs the pipeline (VAE, u = none, k = 1 or by ELBO; mean over seeds), scored
against the published reference (``proj_*`` = the reference, since nothing is masked).

``--hidden-cause NAME:VAR1,VAR2,...`` adds a hidden common cause of the listed variables to the reference of
the datasets whose name starts with NAME, and also scores against the MAG skeleton of that augmented graph
(the best skeleton a method on the observed variables can reach if that cause is real). For P03: the
atmospheric pressure, which drives all four pressure sensors and is absent from the published graph.

``--proxy NAME:COLUMN`` reports how strongly the latents track a column (max |corr| over latents), e.g. the
ambient barometer of P03, or a non-node column such as ``timestamp``.

Example
-------
    python scripts/analyze_benchmark_stress.py --corpus results/benchmarks_marcos/expS \\
        --hidden-cause P03:pressure_upwind,pressure_downwind,pressure_ambient,pressure_intake \\
        --proxy P03:pressure_ambient --proxy P03:timestamp
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from cei_ivae.causal import CausalConfig, discover
from cei_ivae.failure_modes.datasets import DatasetSpec, load_dataset
from cei_ivae.failure_modes.store import load_graph
from cei_ivae.failure_modes.strategies import resolve_max_k
from cei_ivae.metrics import skeleton
from cei_ivae.synthetic.evaluate import Truth
from cei_ivae.synthetic.graphs import mag_skeleton


def prf(target: np.ndarray, est: np.ndarray) -> dict:
    iu = np.triu_indices(len(est), 1)
    st, se = skeleton(target)[iu].astype(bool), skeleton(est)[iu].astype(bool)
    tp, fp, fn = int((st & se).sum()), int((~st & se).sum()), int((st & ~se).sum())
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    return dict(precision=p, recall=r, f1=2 * p * r / (p + r) if p + r else 0.0, n_edges=int(se.sum()))


def parse_map(items):
    out = {}
    for it in items:
        k, v = it.split(":", 1)
        out.setdefault(k, []).append(v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--hidden-cause", action="append", default=[])
    ap.add_argument("--proxy", action="append", default=[])
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    corpus = Path(a.corpus)
    runs = pd.read_csv(corpus / "evaluation" / "runs.csv")
    hidden = {k: v[0].split(",") for k, v in parse_map(a.hidden_cause).items()}
    proxies = parse_map(a.proxy)
    rows, prox_rows = [], []
    for did, g in runs.groupby("dataset_id"):
        card = json.loads((corpus / "datasets" / f"{did}.json").read_text())
        spec = DatasetSpec.from_dict(card["spec"])
        ds = load_dataset(spec)
        t = Truth(spec.ground_truth).align(ds.observed)
        names = ds.observed
        targets = {"reference": t.D}
        for prefix, cols in hidden.items():
            if spec.name.startswith(prefix):
                p = len(names)
                Aa = np.zeros((p + 1, p + 1), dtype=int)
                Aa[:p, :p] = t.D
                Aa[p, [names.index(c) for c in cols]] = 1
                targets["reference + hidden cause (MAG)"] = mag_skeleton(Aa, np.array([p]))
        if "indep_test" not in g:
            g = g.assign(indep_test="fisherz")
        for alpha in sorted(g.alpha.unique()):
            # each pipeline is compared with naive PC using the same CI test
            for test in sorted(g.indep_test.unique()):
                cfg = CausalConfig(alpha=alpha, indep_test=test, max_k=resolve_max_k("auto", len(names)))
                naive = discover(ds.X.astype(float), names, mode="observed", config=cfg).feature_graph.adj
                ests = {"naive PC": [naive]}
                for rule, gg in g[(g.alpha == alpha) & (g.indep_test == test)].groupby("latent_strategy"):
                    lab = "pipeline k=" + ("1" if rule.startswith("fixed") else rule)
                    ests[lab] = [load_graph(corpus / r, observed_only=True).subgraph(names).adj for r in gg.run_dir]
                for tname, T in targets.items():
                    for method, adjs in ests.items():
                        sc = pd.DataFrame([prf(T, e) for e in adjs]).mean()
                        rows.append(dict(dataset=spec.name, alpha=alpha, test=test, target=tname, method=method,
                                         **sc.to_dict()))
        # latents vs proxies
        for prefix, cols in proxies.items():
            if not spec.name.startswith(prefix):
                continue
            for r in g.drop_duplicates(["latent_strategy", "seed"]).itertuples():
                f = corpus / r.run_dir / "latents.npz"
                if not f.exists():
                    continue
                Z = np.load(f)["Z"]
                for c in cols:
                    v = ds.frame[c].to_numpy(dtype=float) if c in ds.frame else None
                    if v is None or len(v) != len(Z):
                        continue
                    cc = [abs(np.corrcoef(Z[:, j], v)[0, 1]) for j in range(Z.shape[1])]
                    prox_rows.append(dict(dataset=spec.name, latent_strategy=r.latent_strategy, seed=r.seed,
                                          k=Z.shape[1], proxy=c, max_abs_corr=max(cc)))
    res = pd.DataFrame(rows).round(3)
    out = corpus / "evaluation" / "analysis"
    out.mkdir(exist_ok=True)
    res.to_csv(out / "stress_scores.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.to_string(index=False))
    if prox_rows:
        pr = pd.DataFrame(prox_rows)
        pr.to_csv(out / "latent_proxies.csv", index=False)
        print("\n== latents vs proxies (max |corr| over latents, mean over seeds) ==")
        print(pr.groupby(["dataset", "latent_strategy", "proxy"]).max_abs_corr.agg(["mean", "min", "max"]).round(3))


if __name__ == "__main__":
    main()
