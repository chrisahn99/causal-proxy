"""Tune the LRpS penalties (alpha, beta) of the common ground on DEVELOPMENT worlds (data seeds >= 1000).

The scored worlds use seeds 0-19, so no scored world is ever seen here. Cells: the linear cells of
``core.yaml`` (c in {4, 10, 18}, nested N in {1000, 5000, 20000}); the core skips LRpS on MLP worlds.

    stage 1 (--stage screen)   full (alpha, beta) grid with LRpS + PC (fast)
    stage 2 (--stage refine)   a finer grid along the ridge found by stage 1, LRpS + PC
    stage 3 (--stage confirm)  the best settings of stages 1-2, plus RQ1's values, with LRpS + GES,
                               the learner of the core

Selection: highest skeleton F1 averaged over worlds, then over the nine cells with equal weight. One pair
(alpha, beta) for all cells: per-cell tuning would hand LRpS knowledge of c. Resumable: one CSV per seed.

    python scripts/common_ground/tune_lrps.py --stage screen  --workers 4
    python scripts/common_ground/tune_lrps.py --stage refine  --workers 4
    python scripts/common_ground/tune_lrps.py --stage confirm --workers 4
"""
import argparse
import os
from multiprocessing import get_context
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")

import pandas as pd

from cei_ivae.proxy import ProxyDataConfig, make_dataset
from cei_ivae.proxy import scoring as S
from cei_ivae.proxy.baselines import run_baseline

ALPHAS = (0.005, 0.01, 0.02, 0.05, 0.1)
BETAS = (0.01, 0.02, 0.05, 0.1, 0.2)
FINE = ((0.0075, 0.01), (0.0075, 0.02), (0.01, 0.03), (0.015, 0.02), (0.015, 0.03), (0.015, 0.05), (0.02, 0.03),
        (0.03, 0.05), (0.03, 0.1))
RQ1_VALUES = (0.02, 0.05)
CELLS = [(c, n) for c in (4, 10, 18) for n in (1000, 5000, 20000)]
FIRST_DEV_SEED = 1000


def one_seed(args):
    seed, learner, pairs, out = args
    path = Path(out) / f"seed{seed}.csv"
    if path.exists():
        return seed
    rows = []
    for c, n in CELLS:
        ds = make_dataset(ProxyDataConfig(n_samples=20000, n_eval=n, n_observed=30, n_hidden=3, hidden_children=c,
                                          expected_degree=2.0, graph="er", mechanism="linear", noise_frac=0.5,
                                          hidden_strength=1.0, n_envs=10, env_strength="medium",
                                          modulation="variance", u_role="A"), seed)
        for a, b in pairs:
            r = run_baseline(learner, ds.X, ctx=ds.U[:, 1:], u=ds.u, lrps_alpha=a, lrps_beta=b)
            s = S.score(ds.truth, r, with_orientation=False)
            rows.append(dict(seed=seed, hidden_children=c, n=n, learner=learner, alpha=a, beta=b,
                             rank=r.info["lrps_rank"], seconds=r.info["seconds"],
                             **{k: s[k] for k in ("skel_f1", "T_recall", "C_linked_share", "O_linked_share")}))
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, path)
    return seed


def ranking(*folders):
    df = pd.concat([pd.read_csv(p) for f in folders for p in sorted(Path(f).glob("seed*.csv"))], ignore_index=True)
    cell = df.groupby(["alpha", "beta", "hidden_children", "n"]).skel_f1.mean()
    r = cell.groupby(level=[0, 1]).agg(["mean", "min"]).rename(columns=dict(mean="f1_mean", min="f1_worst_cell"))
    return df, r.sort_values("f1_mean", ascending=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["screen", "refine", "confirm"], required=True)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--top", type=int, default=4, help="settings of stage 1 re-run in stage 2")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="results/common_ground/tune_lrps")
    a = ap.parse_args()
    out = Path(a.out) / a.stage
    out.mkdir(parents=True, exist_ok=True)
    if a.stage == "screen":
        learner, pairs = "lrps_pc", [(x, y) for x in ALPHAS for y in BETAS]
    elif a.stage == "refine":
        learner, pairs = "lrps_pc", list(FINE)
    else:
        learner = "lrps_ges"
        pairs = list(ranking(Path(a.out) / "screen", Path(a.out) / "refine")[1].index[:a.top])
        pairs += [RQ1_VALUES] if RQ1_VALUES not in pairs else []
    jobs = [(FIRST_DEV_SEED + i, learner, pairs, str(out)) for i in range(a.seeds)]
    with get_context("spawn").Pool(a.workers) as pool:
        for s in pool.imap_unordered(one_seed, jobs):
            print("done seed", s, flush=True)
    df, r = ranking(out)
    r.round(4).to_csv(out / "ranking.csv")
    print(r.round(4).head(10).to_string())
    best = r.index[0]
    b = df[(df.alpha == best[0]) & (df.beta == best[1])]
    print(b.pivot_table(index="hidden_children", columns="n", values="skel_f1").round(3).to_string())


if __name__ == "__main__":
    main()
