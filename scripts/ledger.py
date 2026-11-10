#!/usr/bin/env python
"""Inspect / maintain the ledger of a graph corpus.

Commands
--------
    summary   counts per dataset / status / strategy  (default)
    show      print the ledger (optionally filtered)
    rebuild   regenerate ledger.csv from every meta.json (after merging corpora,
              deleting runs by hand, ...)
    failed    list failed runs with their error

Examples
--------
    python scripts/ledger.py summary --out results/graph_corpus
    python scripts/ledger.py show --out results/graph_corpus --where "aux_strategy=='top1:hetero'"
    python scripts/ledger.py rebuild --out results/graph_corpus
"""

import argparse

import pandas as pd

from cei_ivae.failure_modes import CorpusStore, rebuild_ledger


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", nargs="?", default="summary", choices=["summary", "show", "rebuild", "failed"])
    p.add_argument("--out", default="results/graph_corpus", help="corpus directory")
    p.add_argument("--where", default=None, help="pandas query, e.g. \"dataset_name=='toy' and alpha==0.01\"")
    a = p.parse_args()
    pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_rows", 200)

    if a.command == "rebuild":
        df = rebuild_ledger(a.out)
        print(f"rebuilt ledger with {len(df)} runs")
        return
    df = CorpusStore(a.out).ledger()
    if a.where:
        df = df.query(a.where)
    if a.command == "show":
        print(df[["run_id", "status", "dataset_name", "aux_strategy", "aux_columns", "latent_strategy",
                  "latent_dim", "ivae_preset", "seed", "alpha", "n_edges_observed", "n_edges_latent"]].to_string())
    elif a.command == "failed":
        print(df[df.status == "failed"][["run_id", "dataset_id", "aux_strategy", "latent_strategy", "error"]].to_string())
    else:
        print(f"{len(df)} runs in {a.out}\n")
        print(df.groupby(["dataset_id", "status"]).size().unstack(fill_value=0).to_string(), "\n")
        ok = df[df.status == "ok"]
        if len(ok):
            print("resolved latent dimension per strategy:")
            print(ok.groupby("latent_strategy")["latent_dim"].describe()[["mean", "min", "max"]].round(2).to_string(), "\n")
            print("mean #observed edges per aux strategy:")
            print(ok.groupby("aux_strategy")["n_edges_observed"].mean().round(2).to_string())


if __name__ == "__main__":
    main()
