"""Experiment 3: multi-environment data with hidden confounders and a real u.

The observed DAG comes from a reference graph (default: the G02 graphs in
data/external). We simulate new data on it:
- hidden confounders H_1..H_h, each acting on `fanout` observed nodes;
- an auxiliary variable u = environment label ("e0", "e1", ...);
- u changes the distribution of H only (iVAE assumption), never the
  mechanisms between observed variables.

Regimes (the identifiability conditions of Khemakhem et al. 2020):
  meanvar : mean and variance of H depend on u   -> identifiable setting
  mean    : only the mean of H depends on u       -> Proposition 1, not enough
  none    : H does not depend on u                 -> u is useless (negative control)

One dataset per (graph, regime, number of environments, replicate).
Output in data/environments/<name>/: data.csv (x columns + env),
truth_adjacency.csv (observed DAG), hidden.csv (true H), confounding.json,
plus the manifest configs/datasets/environments_xavier.yaml.

Decoy u-candidates are added by default (env_coarse, random_group, x_proxy, h_enfant),
so that u-selection strategies can be compared against a known best choice (env).

Confounding shape (--confounding): "linear" (x_j += sum_k B_kj H_k) or "nonlinear"
(x_j += g_j(H), g_j a random one-hidden-layer tanh network of the hidden factors acting
on x_j, rescaled to the variance of the linear term). With nonlinear confounding the
observed covariance is no longer "sparse + low rank", so linear deconfounding (LRpS)
loses its guarantee; this is the setting where a nonlinear latent model could help.

Confounding density (--fanouts): an integer >= 1 is a number of observed children
per hidden factor; a value < 1 is a fraction of the observed variables
(e.g. 0.6 = dense confounding, the setting of Frot, Nandy, Maathuis 2019).

Usage:
  python scripts/make_environment_datasets.py
  python scripts/make_environment_datasets.py --n-envs 2 5 10 --regimes meanvar mean none --mechanism tanh
  python scripts/make_environment_datasets.py --fanouts 3 0.6 --mechanism linear tanh --out data/etape1
"""
import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def topological_order(adj):
    A = adj.to_numpy() != 0
    indegree = A.sum(axis=0).astype(int)
    order, ready = [], [i for i in range(len(A)) if indegree[i] == 0]
    while ready:
        i = ready.pop(0)
        order.append(i)
        for j in np.flatnonzero(A[i]):
            indegree[j] -= 1
            if indegree[j] == 0:
                ready.append(j)
    if len(order) != len(A):
        raise ValueError("reference graph has a cycle")
    return order


def signed_uniform(rng, low, high, size):
    return rng.choice([-1.0, 1.0], size=size) * rng.uniform(low, high, size=size)


def confounding_term(H, B, j, confounding, rng, width=16):
    """Contribution of the hidden factors to x_j."""
    linear = H @ B[:, j]
    if confounding == "linear":
        return linear
    acting = np.flatnonzero(B[:, j])
    if len(acting) == 0:
        return linear
    inputs = H[:, acting] * B[acting, j]
    W1 = rng.normal(0.0, 1.5, (len(acting), width))
    b1 = rng.normal(0.0, 1.0, width)
    w2 = rng.normal(0.0, 1.0, width)
    g = np.tanh(inputs @ W1 + b1) @ w2
    g = (g - g.mean()) / (g.std() + 1e-12)
    return g * linear.std()


def choose_children(rng, p, n_hidden, fanout, overlap):
    """Observed children of each hidden factor.

    overlap None : each factor draws its children independently (historical behaviour).
    overlap in [0, 1] : H1 draws `fanout` children; every other factor shares
    round(overlap * fanout) of them with H1 and takes the rest outside H1's children.
    overlap = 0 gives disjoint groups, overlap = 1 identical groups.
    """
    fanout = min(fanout, p)
    if overlap is None:
        return [rng.choice(p, size=fanout, replace=False) for _ in range(n_hidden)]
    first = rng.choice(p, size=fanout, replace=False)
    others = np.setdiff1d(np.arange(p), first)
    n_shared = int(round(overlap * fanout))
    groups = [first]
    for _ in range(1, n_hidden):
        shared = rng.choice(first, size=n_shared, replace=False)
        rest = rng.choice(others, size=min(fanout - n_shared, len(others)), replace=False)
        groups.append(np.concatenate([shared, rest]))
    return groups


def simulate(adj, n_samples, n_hidden, fanout, n_envs, regime, mechanism, rng, confounding="linear",
             observed_root=False, overlap=None):
    names = list(adj.columns)
    p = len(names)
    A = adj.to_numpy() != 0
    W = np.where(A, signed_uniform(rng, 0.5, 1.5, (p, p)), 0.0)

    # Each hidden factor acts on `fanout` distinct observed nodes
    B = np.zeros((n_hidden, p))
    children = []
    for k, idx in enumerate(choose_children(rng, p, n_hidden, fanout, overlap)):
        B[k, idx] = signed_uniform(rng, 0.8, 1.5, len(idx))
        children.append([names[i] for i in sorted(idx)])

    # Environment-dependent distribution of H
    env = rng.integers(n_envs, size=n_samples)
    if regime == "meanvar":
        mu = rng.uniform(-2.0, 2.0, (n_envs, n_hidden))
        sd = np.exp(rng.uniform(-1.0, 1.0, (n_envs, n_hidden)))
    elif regime == "mean":
        mu = rng.uniform(-2.0, 2.0, (n_envs, n_hidden))
        sd = np.ones((n_envs, n_hidden))
    elif regime == "none":
        mu = np.zeros((n_envs, n_hidden))
        sd = np.ones((n_envs, n_hidden))
    else:
        raise ValueError(f"unknown regime {regime}")
    H = mu[env] + sd[env] * rng.standard_normal((n_samples, n_hidden))

    # Optional observed root inside the system (Kim et al.'s "internal auxiliary"):
    # a 5-level variable that shifts every hidden factor AND three observed variables directly.
    direct = np.zeros((n_samples, p))
    root, root_children = None, []
    if observed_root:
        root = rng.integers(5, size=n_samples)
        H = H + rng.uniform(-1.5, 1.5, (5, n_hidden))[root]
        idx = rng.choice(p, size=3, replace=False)
        direct[:, idx] = rng.uniform(-1.5, 1.5, (5, 3))[root]
        root_children = [names[i] for i in sorted(idx)]

    f = np.tanh if mechanism == "tanh" else (lambda v: v)
    X = np.zeros((n_samples, p))
    for j in topological_order(adj):
        parents = np.flatnonzero(A[:, j])
        signal = f(X[:, parents]) @ W[parents, j] if len(parents) else 0.0
        X[:, j] = (signal + confounding_term(H, B, j, confounding, rng) + direct[:, j]
                   + rng.standard_normal(n_samples))
        X[:, j] = (X[:, j] - X[:, j].mean()) / X[:, j].std()  # keep scales comparable along chains

    data = pd.DataFrame(X, columns=names)
    data["env"] = [f"e{e}" for e in env]
    if observed_root:
        data["u_racine"] = [f"r{r}" for r in root]
    hidden = pd.DataFrame(H, columns=[f"H{k + 1}" for k in range(n_hidden)])
    return data, hidden, children, env, root_children


def add_decoys(data, env, n_envs, children, hidden, rng):
    """Extra u-candidates with known quality, to test the u-selection strategies.

    env_coarse   : environments merged into 2 groups (less informative)
    random_group : random labels, independent of H (useless)
    x_proxy      : quintiles of an observed child of H1 (caused by x: violates the iVAE model)
    h_enfant     : quintiles of a noisy child of H1 alone, not caused by x (x indep. u given H)
    u_collision  : quintiles of a noisy child of H1 AND H2 (collider: conditioning on it
                   makes the hidden factors dependent, which violates the factorized prior)
    """
    data["env_coarse"] = np.where(env < max(n_envs // 2, 1), "g0", "g1")
    data["random_group"] = [f"r{r}" for r in rng.integers(n_envs, size=len(data))]
    proxy_source = children[0][0]
    data["x_proxy"] = pd.qcut(data[proxy_source], 5, labels=[f"q{q}" for q in range(5)]).astype(str)
    h1 = hidden.iloc[:, 0].to_numpy()
    enfant = h1 + 0.5 * h1.std() * rng.standard_normal(len(h1))
    data["h_enfant"] = pd.qcut(enfant, 5, labels=[f"h{q}" for q in range(5)]).astype(str)
    if hidden.shape[1] >= 2:
        somme = hidden.iloc[:, 0].to_numpy() + hidden.iloc[:, 1].to_numpy()
        somme = somme + 0.5 * somme.std() * rng.standard_normal(len(somme))
        data["u_collision"] = pd.qcut(somme, 5, labels=[f"c{q}" for q in range(5)]).astype(str)
    return proxy_source


def confounded_pairs(adj, children_lists):
    pairs = set()
    for children in children_lists:
        for a, b in itertools.combinations(children, 2):
            if not adj.loc[a, b] and not adj.loc[b, a]:
                pairs.add(tuple(sorted((a, b))))
    return [list(pair) for pair in sorted(pairs)]


def relative(path, start):
    return os.path.relpath(path, start).replace("\\", "/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/external")
    parser.add_argument("--graphs", nargs="*", default=None,
                        help="reference folders in --source; a trailing * means prefix (default: G02_*)")
    parser.add_argument("--out", default="data/environments")
    parser.add_argument("--manifest", default="configs/datasets/environments_xavier.yaml")
    parser.add_argument("--n-samples", type=int, default=2000)
    parser.add_argument("--n-hidden", type=int, default=2)
    parser.add_argument("--fanouts", type=float, nargs="+", default=[3],
                        help="children per hidden factor (>= 1) or fraction of the observed variables (< 1)")
    parser.add_argument("--n-envs", type=int, nargs="+", default=[2, 5, 10])
    parser.add_argument("--regimes", nargs="+", default=["meanvar", "mean", "none"])
    parser.add_argument("--mechanism", choices=["linear", "tanh"], nargs="+", default=["linear"])
    parser.add_argument("--confounding", choices=["linear", "nonlinear"], nargs="+", default=["linear"])
    parser.add_argument("--replicates", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-dag", action="store_true",
                        help="no edges between observed variables (only H -> x): diagnostic run")
    parser.add_argument("--overlaps", type=float, nargs="*", default=None,
                        help="share of H1's children also affected by the other hidden factors (0 = disjoint, 1 = same)")
    parser.add_argument("--observed-root", action="store_true",
                        help="add u_racine, an observed root that shifts the hidden factors and 3 observed variables")
    parser.add_argument("--no-decoys", action="store_true",
                        help="only the true u (env), no decoy u-candidates")
    args = parser.parse_args()

    source, out, manifest = Path(args.source), Path(args.out), Path(args.manifest)
    # names ending with "*" are prefixes, e.g. --graphs "ER_p30_*" G02_sf_gp_01
    patterns = args.graphs or ["G02_*"]
    folders = sorted(p.name for p in source.iterdir() if (p / "truth_adjacency.csv").exists())
    graphs = [name for name in folders
              if any(name.startswith(pat[:-1]) if pat.endswith("*") else name == pat for pat in patterns)]
    if not graphs:
        raise SystemExit(f"no reference graph matches {patterns} in {source}")
    entries = []

    for g_idx, graph in enumerate(graphs):
        adj = pd.read_csv(source / graph / "truth_adjacency.csv", index_col=0)
        adj.index = adj.index.astype(str)
        adj.columns = adj.columns.astype(str)
        if args.no_dag:
            adj = adj * 0
        p = adj.shape[1]
        overlaps = args.overlaps if args.overlaps else [None]
        combos = itertools.product(args.confounding, overlaps, args.fanouts, args.mechanism, args.regimes,
                                   args.n_envs, range(args.replicates))
        for confounding, overlap, fanout_arg, mechanism, regime, n_envs, rep in combos:
            fanout = int(fanout_arg) if fanout_arg >= 1 else max(2, int(round(fanout_arg * p)))
            # Same hidden structure for every regime / n_envs of a graph replicate:
            # only the role of u changes, so results are comparable across regimes.
            structure_seed = args.seed * 100003 + g_idx * 1009 + rep
            rng = np.random.default_rng([structure_seed, args.n_hidden, fanout])
            data, hidden, children, env, root_children = simulate(
                adj, args.n_samples, args.n_hidden, fanout, n_envs, regime, mechanism, rng,
                confounding, args.observed_root, overlap)
            aux_candidates = ["env"]
            proxy_source = None
            if not args.no_decoys:
                proxy_source = add_decoys(data, env, n_envs, children, hidden, rng)
                aux_candidates += ["env_coarse", "random_group", "x_proxy", "h_enfant"]
                if "u_collision" in data:
                    aux_candidates.append("u_collision")
            if args.observed_root:
                aux_candidates.append("u_racine")
            name = (f"{graph}__env{n_envs}_{regime}_{mechanism}_f{fanout}"
                    f"{'_hnl' if confounding == 'nonlinear' else ''}"
                    f"{'_ur' if args.observed_root else ''}"
                    f"{'' if overlap is None else f'_ov{int(round(overlap * 100))}'}"
                    f"{'_nodag' if args.no_dag else ''}_r{rep}")
            target = out / name
            target.mkdir(parents=True, exist_ok=True)
            data.to_csv(target / "data.csv", index=False)
            hidden.to_csv(target / "hidden.csv", index=False)
            adj.astype(int).to_csv(target / "truth_adjacency.csv")
            pairs = confounded_pairs(adj, children)
            info = {
                "experiment": "environments",
                "source_dataset": graph,
                "regime": regime,
                "n_envs": n_envs,
                "mechanism": mechanism,
                "confounding": confounding,
                "observed_root_children": root_children,
                "overlap": overlap,
                "shared_children": sorted(set(children[0]).intersection(*children[1:])) if len(children) > 1 else [],
                "fanout": fanout,
                "fanout_frac": round(fanout / p, 3),
                "replicate": rep,
                "hidden": list(hidden.columns),
                "hidden_children": children,
                "confounded_pairs": pairs,
                "aux_candidates": aux_candidates,
                "x_proxy_source": proxy_source,
            }
            (target / "confounding.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
            entries.append({
                "name": name,
                "path": relative(target / "data.csv", manifest.parent),
                "observed": list(adj.columns),
                "aux_candidates": aux_candidates,
                "preprocessing": [{"name": "standardize"}],
                "ground_truth": relative(target / "truth_adjacency.csv", manifest.parent),
                "notes": f"simulated: {regime}, {n_envs} environments, {args.n_hidden} hidden factors",
            })
            print(f"{name}: confounded pairs={len(pairs)}")

    manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest, "w", encoding="utf-8") as handle:
        yaml.safe_dump({"datasets": entries}, handle, sort_keys=False, allow_unicode=False)
    print(f"wrote {manifest} with {len(entries)} datasets")


if __name__ == "__main__":
    main()
