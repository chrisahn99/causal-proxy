"""Compare five PC inputs on held-out rows from synthetic linear causal graphs."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from cei_ivae.failure_modes.grid import BUILTIN_PRESETS
from cei_ivae.failure_modes.runner import build_configs
from cei_ivae.proxy import CITester, pc_always
from cei_ivae.synthetic.graphs import random_dag, topological_order
from cei_ivae.training import encode_latents, train_ivae


METHODS = ("x_only", "oracle", "pca", "vae", "ivae")
LEARNED_METHODS = ("pca", "vae", "ivae")
R2_TOLERANCE = 0.05


class FixedProxy:
    """The same complete held-out latent block for every pair tested by PC."""

    def __init__(self, values):
        self.values = values
        self.k = values.shape[1]

    def pair_key(self, i, j):
        return ()

    def get(self, key):
        return self.values


def random_structure(nodes, rng):
    adjacency = random_dag(nodes, expected_degree=2.0, graph="er", rng=rng)
    while not adjacency.any():
        adjacency = random_dag(nodes, expected_degree=2.0, graph="er", rng=rng)
    weights = rng.uniform(0.35, 0.95, (nodes, nodes)) * rng.choice([-1, 1], (nodes, nodes))
    links = adjacency * weights

    # Plant a direct edge whose endpoints also share H1, and give H2 a child in common with H1.
    direct_pair = np.argwhere(adjacency)[rng.integers(adjacency.sum())]
    anchors = (direct_pair, direct_pair[:1], np.empty(0, dtype=int))
    hidden_links = np.zeros((3, nodes))
    for j, fixed in enumerate(anchors):
        available = np.setdiff1d(np.arange(nodes), fixed)
        children = np.r_[fixed, rng.choice(available, size=5 - len(fixed), replace=False)]
        hidden_links[j, children] = rng.uniform(0.30, 1.10, 5) * rng.choice([-1, 1], 5)
    return links, hidden_links, rng.uniform(0.40, 0.90, nodes)


def simulate(seed, nodes, samples_per_env, test_rows):
    rng = np.random.default_rng(seed)
    if nodes == 6:
        links = np.zeros((nodes, nodes))
        links[0, 2] = links[3, 5] = 0.9
        hidden_links = np.array([[1, 1, 0, 0, 0, 0], [0, 0, 0, 1, 1, 0]])
        noise = 0.5
    else:
        graph_rng = np.random.default_rng([seed, 913])
        links, hidden_links, noise = random_structure(nodes, graph_rng)

    q = len(hidden_links)
    variances = np.vstack([np.ones(q), 1 + 3 * np.eye(q)])
    env = np.repeat(np.arange(q + 1), samples_per_env)
    h = rng.normal(size=(len(env), q)) * np.sqrt(variances[env])
    x = rng.normal(size=(len(env), nodes)) * noise + h @ hidden_links
    for child in topological_order(links != 0):
        x[:, child] += x @ links[:, child]

    # PC sees reference-environment rows only. Training still includes every environment.
    test = np.sort(rng.choice(np.flatnonzero(env == 0), size=test_rows, replace=False))
    train = np.setdiff1d(np.arange(len(env)), test)
    u = np.eye(q + 1, dtype=np.float32)[env]
    return x, h, u, train, test, links, hidden_links


def fit_neural(x_train, x_test, u_train, u_test, k, seed, epochs):
    preset = BUILTIN_PRESETS["fast"]
    config = {
        "model": preset["model"],
        "training": {**preset["training"], "epochs": epochs, "device": "cpu", "log_every": 0},
    }
    model_config, train_config = build_configs(config, k, seed)
    fit = train_ivae(x_train, u_train, model_config, train_config)
    if fit.best_epoch == 0:
        raise RuntimeError(f"No usable validation epoch for seed {seed} (aux_dim={u_train.shape[1]})")
    return encode_latents(fit.model, x_test, u_test), fit.best_epoch


def r2_per_factor(h, z):
    """Descriptive linear R² on test rows, after the encoders have been frozen."""
    design = np.column_stack([np.ones(len(z)), z])
    weights = np.linalg.lstsq(design, h, rcond=None)[0]
    error = np.sum((h - design @ weights) ** 2, axis=0)
    total = np.sum((h - h.mean(axis=0)) ** 2, axis=0)
    return 1 - error / total


def run_seed(args, seed):
    x, h, u, train, test, links, hidden_links = simulate(seed, args.nodes, args.samples_per_env, args.test_rows)
    scaler = StandardScaler().fit(x[train])
    x_train, x_test = scaler.transform(x[train]), scaler.transform(x[test])
    h_test = h[test]
    k = h.shape[1]
    pca = PCA(n_components=k, svd_solver="full").fit(x_train)
    vae, vae_epoch = fit_neural(
        x_train, x_test, u[train, :0], u[test, :0], k, seed, args.epochs
    )
    ivae, ivae_epoch = fit_neural(x_train, x_test, u[train], u[test], k, seed, args.epochs)
    latents = {"x_only": None, "oracle": h_test, "pca": pca.transform(x_test), "vae": vae, "ivae": ivae}
    epochs = {"vae": vae_epoch, "ivae": ivae_epoch}

    all_pairs = list(combinations(range(x.shape[1]), 2))
    true_edges = {pair for pair in all_pairs if links[pair] or links[pair[::-1]]}
    has_parent = (hidden_links != 0).astype(int)
    shared = has_parent.T @ has_parent
    shared_pairs = {pair for pair in all_pairs if shared[pair]}
    confounded_only = shared_pairs - true_edges
    direct_and_confounded = shared_pairs & true_edges
    summaries, predictions, r2_scores = [], {}, {}
    for name in METHODS:
        z = latents[name]
        if z is not None and (not np.isfinite(z).all() or np.linalg.matrix_rank(z - z.mean(0)) < k):
            raise RuntimeError(f"Invalid or rank-deficient latent block for {name}, seed {seed}")
        provider = None if z is None else FixedProxy(z)
        tester = CITester(x_test, provider, method="fisherz")
        max_k = None if args.nodes == 6 else 3
        result = pc_always(tester, alpha=args.alpha, max_k=max_k, footprints=False, orient_edges=False)
        estimated = {pair for pair in all_pairs if result.adj[pair]}
        predictions[name] = estimated
        scores = [None] * k if z is None else r2_per_factor(h_test, z)
        r2_scores[name] = scores
        kept = len(estimated & true_edges)
        summaries.append({
            "seed": seed, "method": name, "train_rows": len(train), "test_rows": len(test),
            "test_env": "A", "alpha": args.alpha, "max_x_conditioning": max_k,
            "best_epoch": epochs.get(name),
            **{f"r2_h{j}": score for j, score in enumerate(scores, 1)},
            "true_edges": len(true_edges), "true_edges_kept": kept,
            "missed_edges": len(true_edges - estimated), "false_edges": len(estimated - true_edges),
            "confounded_pairs": len(confounded_only), "confounded_pairs_linked": len(estimated & confounded_only),
            "direct_and_confounded": len(direct_and_confounded),
            "direct_and_confounded_kept": len(estimated & direct_and_confounded),
            "skeleton_f1": 2 * kept / (len(estimated) + len(true_edges)), "ci_tests": tester.n_tests,
        })

    edges = [
        {"seed": seed, "node_a": f"X{i + 1}", "node_b": f"X{j + 1}",
         "true_edge": int((i, j) in true_edges), "confounded_pair": int((i, j) in confounded_only),
         "shared_hidden_causes": shared[i, j], "weight_a_to_b": links[i, j], "weight_b_to_a": links[j, i],
         **{name: int((i, j) in predictions[name]) for name in METHODS}}
        for i, j in all_pairs
    ]
    comparisons = []
    for left, right in combinations(LEARNED_METHODS, 2):
        gaps = np.abs(r2_scores[left] - r2_scores[right])
        comparisons.append({
            "seed": seed, "method_a": left, "method_b": right,
            **{f"r2_gap_h{j}": gap for j, gap in enumerate(gaps, 1)},
            "max_r2_gap": max(gaps), "r2_tolerance": R2_TOLERANCE,
            "matched_per_factor": int(max(gaps) <= R2_TOLERANCE),
            "edge_disagreements": len(predictions[left] ^ predictions[right]),
        })
    return summaries, edges, comparisons


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--nodes", type=int, choices=[6, 10, 30], default=10,
                        help="6 reproduces the fixed pilot; 10 and 30 draw independent sparse graphs")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--samples-per-env", type=int, default=500)
    parser.add_argument("--test-rows", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--alpha", type=float, default=0.01)
    args = parser.parse_args()
    if args.out is None:
        args.out = Path("results/rq3_pilot") if args.nodes == 6 else Path(f"results/rq3_linear_{args.nodes}")
    if args.seeds is None:
        args.seeds = list(range(3 if args.nodes == 6 else 10))
    if not 10 <= args.test_rows < args.samples_per_env:
        parser.error("--test-rows must be at least 10 and smaller than --samples-per-env")
    if args.epochs < 1 or not 0 < args.alpha < 1:
        parser.error("--epochs must be positive and --alpha must be between 0 and 1")
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must contain distinct nonnegative integers")

    torch.set_num_threads(1)
    summaries, edges, comparisons = [], [], []
    for seed in args.seeds:
        print(f"Running seed {seed}", flush=True)
        seed_summaries, seed_edges, seed_comparisons = run_seed(args, seed)
        summaries.extend(seed_summaries)
        edges.extend(seed_edges)
        comparisons.extend(seed_comparisons)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "summary.csv", summaries)
    write_csv(args.out / "edges.csv", edges)
    write_csv(args.out / "comparisons.csv", comparisons)
    print(f"Wrote {len(summaries)} graph summaries and {len(edges)} edge comparisons to {args.out}")


if __name__ == "__main__":
    main()
