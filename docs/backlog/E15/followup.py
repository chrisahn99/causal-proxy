"""E15 follow-up, designed AFTER rule X1 missed its bar for iVAE at c = 4 (lower bound 0.896 for a bar of 0.90).

    PYTHONPATH=src python docs/backlog/E15/followup.py --workers 8      # runs, resumes, writes followup.csv

Is the 5 % drop in false links due to holding rows out, or to training luck? Same 20 worlds at c = 4, five new training seeds (2-6), three arms:
full       one iVAE on all rows;
split      the sweep's cross-fitting: five iVAEs, each row encoded by the one that did not see it;
patchwork  five iVAEs trained on ALL rows from five seeds, glued together row by row as in ``split``. Nothing is held out."""
import argparse
import os
import time
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

from cei_ivae.proxy.citests import CITester
from cei_ivae.proxy.encoders import ProxyProvider, ProxySpec, _folds, _ols_fit, _ols_predict, build_proxy
from cei_ivae.proxy.generator import ProxyDataConfig, make_dataset
from cei_ivae.proxy.queries import oracle_bank
from cei_ivae.proxy.signed_analysis import boot, boot_ratio
from cei_ivae.proxy.signed_study import _scores, run_pc
from cei_ivae.proxy.sweep import expand_jobs, load_config

ROOT, HERE = Path(__file__).resolve().parents[3], Path(__file__).parent
OUT, SEEDS = ROOT / "results/backlog/E15/followup", range(2, 7)


class Patchwork(ProxyProvider):
    def _compute(self, key):
        K = 5
        folds = _folds(self.n, K, self.seed)
        encs = [self._fit(self.X, self.U, np.arange(self.n), tag=100 + f) for f in range(K)]
        ref = encs[0](self.X, self.U)
        Z = np.zeros((self.n, self.k))
        for f, enc in enumerate(encs):
            Zf = enc(self.X, self.U)
            Zf = Zf if f == 0 else _ols_predict(Zf, _ols_fit(Zf, ref))
            Z[folds == f] = Zf[folds == f]
        return Z


def job(a):
    data, seed, ms = a
    path = OUT / f"s{seed}_m{ms}.csv"
    if path.exists():
        return path.name
    import torch
    torch.set_num_threads(1)
    ds = make_dataset(ProxyDataConfig(**data), seed)
    ctx, bank = ds.U[:, 1:].astype(float), oracle_bank(ds.truth).query("cls == 'C'")
    full = ProxySpec(kind="ivae", k="q")
    rows = []
    for arm in ("full", "split", "patchwork"):
        bp = Patchwork(full, ds.X, ds.U, ds.H, seed=ms) if arm == "patchwork" else build_proxy(
            full if arm == "full" else ProxySpec(kind="ivae", k="q", encoder="crossfit", folds=5), ds.X, ds.U, ds.H, seed=ms)
        adj, _, _ = run_pc(ds.X, bp, ctx)
        t = CITester(ds.X, bp, extra=ctx)
        rows.append(dict(seed=seed, model_seed=ms, arm=arm, **_scores(ds.truth, adj),
                         abs_C=np.mean([abs(t.partial_corr(i, j, S)) for i, j, S in zip(bank.i, bank.j, bank.S)])))
    pd.DataFrame(rows).to_csv(path, index=False)
    return path.name


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    worlds = {j["data_seed"]: j["data"] for j in expand_jobs(load_config(ROOT / "configs/backlog/E15_crossfit.yaml"))
              if j["data"]["hidden_children"] == 4}
    t0 = time.time()
    with get_context("spawn").Pool(a.workers) as pool:
        for _ in pool.imap_unordered(job, [(d, s, m) for s, d in worlds.items() for m in SEEDS]):
            pass
    r = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("s*.csv"))])
    assert len(r) == 20 * 5 * 3
    r["false_links"] = r.C_linked + r.O_linked
    w = r.groupby(["seed", "arm"])[["false_links", "skel_f1", "T_recall", "abs_C"]].mean().unstack()   # seeds averaged within a world first
    rows = []
    for m in ("false_links", "skel_f1", "T_recall", "abs_C"):
        for x, y in (("split", "full"), ("patchwork", "full"), ("split", "patchwork")):
            rows.append(dict(metric=m, comparison=f"{x} - {y}", mean_x=w[m][x].mean(), mean_y=w[m][y].mean(), **boot(w[m][x] - w[m][y])))
            if m in ("false_links", "abs_C"):
                rows.append(dict(metric=m, comparison=f"{x} / {y}", mean_x=w[m][x].mean(), mean_y=w[m][y].mean(), **boot_ratio(w[m][x], w[m][y])))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "followup.csv", index=False, float_format="%.5g")
    print(f"{time.time() - t0:.0f}s")
    print(t.round(4).to_string(index=False))
    f = r[r.arm == "full"].pivot(index="seed", columns="model_seed", values="false_links")
    print("full: mean over worlds per training seed", f.mean().round(1).to_dict(), "| sd between seeds within a world", round(f.std(axis=1, ddof=1).mean(), 2))
