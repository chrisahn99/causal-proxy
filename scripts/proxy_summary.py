#!/usr/bin/env python
"""Quick tables from a proxy sweep (results/proxy/<name>/runs.csv).

Examples
--------
    # default: F1, spurious and missed edges, gain over naive, per proxy and learner
    python scripts/proxy_summary.py --out results/proxy/smoke

    # your own grouping and metrics, restricted with --where (pandas query syntax)
    python scripts/proxy_summary.py --out results/proxy/rq1 --by n_samples proxy \\
        --metrics proj_fp spurious_confounded span_r2 --where "learner == 'pc_always'"

    # predictive validity of diagnostics for the gain over naive discovery
    python scripts/proxy_summary.py --out results/proxy/rq4 --validity spec_excess spec_top1 copy_r2_max
"""

import argparse

import pandas as pd

from cei_ivae.proxy import analysis as A

DEFAULT_METRICS = ["proj_f1", "gain_proj_f1", "proj_fp", "spurious_confounded", "proj_fn", "span_r2", "mcc"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="sweep output directory")
    ap.add_argument("--by", nargs="+", default=["proxy", "learner"])
    ap.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS)
    ap.add_argument("--where", help="pandas query applied first, e.g. \"ci_test == 'fisherz'\"")
    ap.add_argument("--validity", nargs="+", help="signals whose predictive validity for gain_proj_f1 to report")
    ap.add_argument("--save", help="write the table to this CSV")
    a = ap.parse_args()
    df = A.add_gain(A.load_runs(a.out), ["proj_f1", "proj_fp", "proj_fn"])
    if a.where:
        df = df.query(a.where)
    pd.set_option("display.width", 200, "display.max_columns", 40, "display.max_rows", 200)
    if a.validity:
        tab = A.predictive_validity(df[df.kind != "none"], a.validity, target="gain_proj_f1")
    else:
        metrics = [m for m in a.metrics if m in df.columns]
        tab = A.summarize(df, a.by, metrics)
        tab = tab[[*a.by, *[c for c in tab.columns if c.endswith("_mean")], "n"]]
    print(tab.round(3).to_string(index=False))
    if a.save:
        tab.to_csv(a.save, index=False)


if __name__ == "__main__":
    main()
