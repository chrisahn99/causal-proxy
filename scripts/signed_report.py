"""Summarise a signed-coupling study folder and apply the decision rule (docs/SIGNED_COUPLING.md, Section 1).

    python scripts/signed_report.py --root results/signed --out docs/signed_coupling
    python scripts/signed_report.py --root results/backlog/E04 --out docs/backlog/E04 --split c n   # one report per cell

``--root`` holds one sub-folder per study (signed/, corrections/, second_view/, null/, swap/, natural/); those that exist
are reported. The verdict needs signed/.
"""
import argparse
from pathlib import Path

import pandas as pd

from cei_ivae.proxy import signed_analysis as A
from cei_ivae.proxy.signed_study import load_tables

FNS = dict(signed=A.signed_tables, corrections=A.corrections_tables, second_view=A.second_view_tables,
           null=A.null_tables, swap=A.swap_tables, natural=A.natural_tables)


def report(raw, out):
    out.mkdir(parents=True, exist_ok=True)
    done = {k: FNS[k](t) for k, t in raw.items()}
    for tabs in done.values():
        for name, df in tabs.items():
            df.to_csv(out / f"{name}.csv", index=False, float_format="%.5g")
    if "signed" in done:
        v = A.verdict(done["signed"], done.get("corrections"), done.get("second_view"))
        v.to_csv(out / "verdict.csv", index=False, float_format="%.5g")
        print(v.round(4).to_string(index=False))
    else:
        for tabs in done.values():
            for name, df in tabs.items():
                print(f"\n## {name}\n{df.round(3).to_string(index=False)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results/signed")
    ap.add_argument("--out", default="docs/signed_coupling")
    ap.add_argument("--split", nargs="*", default=[], help="one report per value of these columns: c n degree graph")
    a = ap.parse_args()
    root = Path(a.root)
    raw = {k: load_tables(root / k) for k in FNS if any((root / k / "parts").glob("[!.]*/*.csv.gz"))}
    if not raw:
        raise SystemExit(f"no finished jobs under {root}")
    with pd.option_context("display.width", 170, "display.max_rows", 400, "display.max_columns", 40):
        if not a.split:
            report(raw, Path(a.out))
        else:
            cells = pd.concat([next(iter(t.values()))[a.split] for t in raw.values()]).drop_duplicates()
            for vals in cells.sort_values(a.split).itertuples(index=False, name=None):
                name = "_".join(f"{k}{v}" for k, v in zip(a.split, vals))
                print(f"\n=== {name}")
                sub = {k: {n: df[(df[a.split] == list(vals)).all(axis=1)] for n, df in t.items()} for k, t in raw.items()}
                report({k: t for k, t in sub.items() if all(len(x) for x in t.values())}, Path(a.out) / name)
