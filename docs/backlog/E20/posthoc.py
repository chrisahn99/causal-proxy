"""Three checks designed AFTER reading the tables of compare.py. No training.

    PYTHONPATH=src python docs/backlog/E20/posthoc.py

spread_ci        95 % world bootstrap of the share of the variance of the F1 change that comes from the training (R3)
retraining_gaps  how much one more training moves F1, recovery and leakage of the untouched proxy
exceptions       every world and encoder where mirroring does not raise F1 in at least one training
"""
import itertools

import numpy as np
import pandas as pd

from compare import KEY, OUT, PATHS, PROXIES, changes, load

if __name__ == "__main__":
    tabs = {m: load(m) for m in PATHS}
    x = changes(tabs)
    leak = pd.concat([t["bank"].groupby(KEY).leak.mean().reset_index().assign(training=m) for m, t in tabs.items()])
    x = x.merge(leak, on=KEY + ["training"])
    assert len(x) == 36 * 4 * 3

    def split(a):
        w = a.var(axis=1, ddof=1).mean()
        return w, max(a.mean(1).var(ddof=1) - w / a.shape[1], 0.0)

    rng, rows = np.random.default_rng(0), []
    for p in PROXIES:
        A = {c: g.pivot(index="seed", columns="training", values="change").to_numpy() for c, g in x[x.proxy == p].groupby("c")}
        for cs in ((4, 10, 18), (4,), (10,), (18,)):
            def share(f):
                w, b = np.mean([split(f(A[c])) for c in cs], axis=0)
                return w / (w + b)
            bs = [share(lambda a: a[rng.integers(0, len(a), len(a))]) for _ in range(5000)]
            rows.append(dict(proxy=p, c="all" if len(cs) == 3 else cs[0], training_share=share(lambda a: a),
                             lo=np.quantile(bs, .025), hi=np.quantile(bs, .975)))
    res = {"spread_ci": pd.DataFrame(rows)}

    rows = []
    for p, g in x.groupby("proxy"):
        r = dict(proxy=p)
        for v in ("native", "r2", "leak"):
            w = g.pivot(index=["c", "seed"], columns="training", values=v)
            d = pd.concat([(w[a] - w[b]).abs() for a, b in itertools.combinations(tabs, 2)], axis=1)
            r[f"mean_gap_{v}"], r[f"max_gap_{v}"] = d.to_numpy().mean(), d.to_numpy().max()
            if v == "r2":
                r["worlds_recovery_gap_above_0.05"] = int((d.max(axis=1) > .05).sum())
        r["mirror_change"] = g.change.mean()
        rows.append(r)
    res["retraining_gaps"] = pd.DataFrame(rows)
    w = x.pivot(index=["proxy", "c", "seed"], columns="training", values="change")
    res["exceptions"] = w[(w <= 0).any(axis=1)].add_prefix("training_").reset_index()
    for name, d in res.items():
        d.to_csv(OUT / f"{name}.csv", index=False, float_format="%.5g")
        print(f"\n## {name}\n{d.round(3).to_string(index=False)}")
