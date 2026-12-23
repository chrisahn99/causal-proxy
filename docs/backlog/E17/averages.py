"""E17, post hoc: match on the two numbers a paper would print (recovery and leakage, each averaged over the world)
instead of leakage pair by pair. Same tolerances (0.01 / 0.005). Needs directions.py to have run.

    PYTHONPATH=src python docs/backlog/E17/averages.py      # writes matched_on_averages.csv
"""
import numpy as np
import pandas as pd

from cei_ivae.proxy.signed_analysis import boot
from reading import OUT, pairs

if __name__ == "__main__":
    key = ["c", "seed", "proxy_a", "seed_a", "proxy_b", "seed_b"]
    x = pairs().merge(pd.read_csv(OUT / "directions_pairs.csv.gz"), on=key, validate="one_to_one")
    avg = (x.dr2 <= .01) & ((x.leak_a - x.leak_b).abs() <= .005)
    strict = (x.dr2 <= .01) & (x.leak_gap_pairwise <= .005)
    assert not (strict & ~avg).any()
    x["set"] = np.where(strict, "also matched pair by pair", np.where(avg, "matched on averages only", "no match"))
    x["pca"] = np.where((x.kind_a == "pca") ^ (x.kind_b == "pca"), "PCA against another kind", "other")
    rows = []
    for (s, c, p), h in list(x.groupby(["set", "c", "pca"])) + [((s, c, "any"), h) for (s, c), h in x.groupby(["set", "c"])]:
        w = h.groupby("seed")[["jaccard", "df1", "flips", "sign_corr", "shared"]].mean()
        j, f = boot(w.jaccard), boot(w.df1)
        rows.append({"set": s, "c": c, "pairs": p, "encoder_pairs": len(h), "worlds": len(w), "jaccard": j["mean"], "jaccard_lo": j["lo"],
                     "jaccard_hi": j["hi"], "f1_gap": f["mean"], "f1_gap_lo": f["lo"], "f1_gap_hi": f["hi"], "flips": w.flips.mean(),
                     "sign_corr": w.sign_corr.mean(), "shared": w.shared.mean()})
    t = pd.DataFrame(rows).sort_values(["set", "c", "pairs"])
    t.to_csv(OUT / "matched_on_averages.csv", index=False, float_format="%.5g")
    print(t.round(3).to_string(index=False))
    h = x[avg & ~strict & (x.pca != "other") & (x.c == 4)]
    print(h[["seed", "proxy_a", "proxy_b", "r2_a", "r2_b", "leak_a", "leak_b", "f1_a", "f1_b", "jaccard", "sign_corr"]].round(3).to_string())
