#!/usr/bin/env python
"""RQ2 / T6: leave-pair-out on benchmarks with a known graph (root-masked B01 and G01).

The masked datasets come from the benchmark batch of experiments/marcos (scripts/prepare_benchmarks.py,
--mask-k 1 2 --max-sets 3): one CSV + sidecar YAML + truth/<name>_truth.npz per dataset, in the format of
cei_ivae.synthetic, so cei_ivae.synthetic.evaluate.Truth reads them directly. The hidden H is the masked
root(s); the target is the latent projection over the remaining variables.

Prediction from the benchmark batch: on B01, H is almost fully recoverable from x (R^2 ~ 0.95), so the
in-sample encoders lose through leakage (M2) and leave-pair-out should give the edges back. On G01, x
carries little of H (R^2 0.4-0.55), so residual confounding (M1) dominates and leave-pair-out cannot
deconfound. There is no auxiliary variable u in these data, hence linear proxies only (xproj, pca).

    python scripts/rq2_t6_benchmarks.py --workers 4
    python scripts/rq2_t6_benchmarks.py --collect
    python scripts/rq2_t6_benchmarks.py --ci-test gcm --workers 7     # non-linear test (GCM, RFF regressions)

With --ci-test gcm the results go to results/proxy/rq2_t6_benchmarks_gcm unless --out is given.
"""

import argparse
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path("data/processed/benchmarks")
SETS = [("B01", "mask1"), ("B01", "mask2"), ("G01", "mask1"), ("G01", "mask2")]
PROXIES = [dict(kind="none"), dict(kind="oracle"), dict(kind="noisy_oracle", r2=0.9),
           *[dict(kind="xproj", encoder=e) for e in ("insample", "lpo_exact", "lno_true", "lno_est")],
           *[dict(kind="pca", k="q", encoder=e) for e in ("insample", "lpo_exact", "lno_true", "lno_est")]]


def datasets():
    for bench, mask in SETS:
        for y in sorted((ROOT / bench / mask).glob("*.yaml")):
            yield bench, mask, y


def run_one(args):
    bench, mask, ypath, out, alpha, max_k, ci_test, regressor = args
    import warnings
    warnings.filterwarnings("ignore")
    from cei_ivae.proxy import CITester, ProxySpec, build_proxy, pc_always, x_graph_metrics
    from cei_ivae.proxy.metrics import footprint_metrics, leakage, proxy_metrics
    from cei_ivae.synthetic.evaluate import Truth
    ypath = Path(ypath)
    part = Path(out) / "parts" / f"{ypath.stem}.csv"
    if part.exists():
        return ypath.stem, None
    try:
        side = yaml.safe_load(ypath.read_text())
        names = side["observed"]
        X = pd.read_csv(ypath.with_suffix(".csv"))[names].to_numpy(float)
        X = (X - X.mean(0)) / (X.std(0) + 1e-12)
        truth = Truth(ypath.parent / side["ground_truth"]).align(names)
        H = truth.H
        U = np.zeros((len(X), 1), np.float32)
        adj = (truth.D + truth.D.T) > 0
        # recoverability ceiling: R^2 of H from all of x (linear), as in the benchmark batch
        Xc = np.column_stack([X, np.ones(len(X))])
        res = H - Xc @ np.linalg.lstsq(Xc, H, rcond=None)[0]
        ceil = float(np.mean(1 - res.var(0) / H.var(0)))
        rows = []
        for p in PROXIES:
            spec = ProxySpec(**p)
            t0 = time.time()
            prov = build_proxy(spec, X, U, H, seed=0, adjacency=adj if spec.encoder == "lno_true" else None)
            r = pc_always(CITester(X, prov, method=ci_test, regressor=regressor), alpha=alpha, max_k=max_k)
            row = dict(dataset=ypath.stem, benchmark=bench, mask=mask, q=H.shape[1], d=X.shape[1], n=len(X),
                       r2_h_given_x=ceil, proxy=spec.label(), kind=spec.kind, encoder=prov.encoder,
                       ci_test=ci_test, alpha=alpha, seconds=round(time.time() - t0, 2))
            row.update(proxy_metrics(truth, prov))
            row.update(leakage(truth, X, prov))
            row.update(x_graph_metrics(truth, r))
            row.update(footprint_metrics(truth, prov, r))
            row.update({k: v for k, v in prov.info.items() if k.startswith("lno_")})
            rows.append(row)
        tmp = part.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False)
        tmp.replace(part)
        return ypath.stem, None
    except Exception:
        (Path(out) / "errors" / f"{ypath.stem}.txt").write_text(traceback.format_exc())
        return ypath.stem, "error"


def collect(out: Path) -> pd.DataFrame:
    parts = sorted((out / "parts").glob("*.csv"))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df.to_csv(out / "runs.csv", index=False)
    print(f"{len(df)} rows from {len(parts)} datasets -> {out / 'runs.csv'}")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--max-k", type=int, default=3)
    ap.add_argument("--ci-test", default="fisherz", choices=["fisherz", "gcm", "kci"])
    ap.add_argument("--regressor", default="rff", choices=["rff", "linear"], help="gcm regressions")
    ap.add_argument("--collect", action="store_true")
    args = ap.parse_args()
    out = Path(args.out or ("results/proxy/rq2_t6_benchmarks" +
                            ("" if args.ci_test == "fisherz" else f"_{args.ci_test}")))
    for sub in ("parts", "errors"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if not args.collect:
        jobs = [(b, m, str(y), str(out), args.alpha, args.max_k, args.ci_test, args.regressor)
                for b, m, y in datasets()]
        print(f"{len(jobs)} datasets -> {out}", flush=True)
        if args.workers > 1:
            from multiprocessing import get_context
            with get_context("spawn").Pool(args.workers) as pool:
                for i, (name, err) in enumerate(pool.imap_unordered(run_one, jobs), 1):
                    print(f"[{i}/{len(jobs)}] {name}" + (" ERROR" if err else ""), flush=True)
        else:
            for i, j in enumerate(jobs, 1):
                name, err = run_one(j)
                print(f"[{i}/{len(jobs)}] {name}" + (" ERROR" if err else ""), flush=True)
    collect(out)


if __name__ == "__main__":
    main()
