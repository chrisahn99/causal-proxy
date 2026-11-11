"""Evaluate corpus graphs against the ground truth of the external datasets.

For each run of the ledger: compare the observed-variable subgraph with
data/external/<name>/truth_adjacency.csv. Also add the PC-on-X baseline
(no latents) for every dataset and every alpha found in the ledger.

Adjacency convention: A[i, j] = 1, A[j, i] = 0 means i -> j;
A[i, j] = A[j, i] = 1 means i - j (undirected, left unoriented by PC).
Undirected edges are not counted as orientation errors (CPDAG output).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from causallearn.search.ConstraintBased.PC import pc


def edge_sets(adj):
    names = list(adj.columns)
    A = adj.to_numpy()
    skeleton, directed, undirected = set(), set(), set()
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ij, ji = A[i, j] != 0, A[j, i] != 0
            if not (ij or ji):
                continue
            pair = frozenset((names[i], names[j]))
            skeleton.add(pair)
            if ij and ji:
                undirected.add(pair)
            elif ij:
                directed.add((names[i], names[j]))
            else:
                directed.add((names[j], names[i]))
    return skeleton, directed, undirected


def safe_ratio(num, den):
    return num / den if den else np.nan


def score(pred_adj, true_adj):
    names = list(true_adj.columns)
    pred_adj = pred_adj.loc[names, names]
    pred_skel, pred_dir, pred_undir = edge_sets(pred_adj)
    true_skel, true_dir, _ = edge_sets(true_adj)
    tp = len(pred_skel & true_skel)
    precision = safe_ratio(tp, len(pred_skel))
    recall = safe_ratio(tp, len(true_skel))
    f1 = safe_ratio(2 * precision * recall, precision + recall) if tp else 0.0
    dir_on_true = [e for e in pred_dir if frozenset(e) in true_skel]
    correct = sum(e in true_dir for e in dir_on_true)
    wrong = len(dir_on_true) - correct
    return {
        "n_true_edges": len(true_skel),
        "n_pred_edges": len(pred_skel),
        "tp": tp,
        "fp": len(pred_skel - true_skel),
        "fn": len(true_skel - pred_skel),
        "skel_precision": precision,
        "skel_recall": recall,
        "skel_f1": f1,
        "oriented_correct": correct,
        "oriented_wrong": wrong,
        "undirected_true": len(pred_undir & true_skel),
        "orient_accuracy": safe_ratio(correct, correct + wrong),
    }


def pc_on_observed(data_path, alpha):
    data = pd.read_csv(data_path)
    names = list(data.columns)
    X = ((data - data.mean()) / data.std()).to_numpy()
    G = pc(X, alpha, "fisherz", show_progress=False).G.graph
    # causal-learn: G[j, i] = 1 and G[i, j] = -1 means i -> j; both -1 means i - j
    A = np.zeros((len(names), len(names)), dtype=int)
    for i in range(len(names)):
        for j in range(len(names)):
            if i == j:
                continue
            if (G[j, i] == 1 and G[i, j] == -1) or (G[i, j] == -1 and G[j, i] == -1):
                A[i, j] = 1
    return pd.DataFrame(A, index=names, columns=names)


def resolve_run_dir(run_dir, corpus):
    path = Path(run_dir)
    for candidate in (path, corpus / path, corpus / "graphs" / path):
        if (candidate / "adjacency.csv").exists():
            return candidate
    raise FileNotFoundError(f"adjacency.csv not found for {run_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="results/graph_corpus_xavier")
    parser.add_argument("--data-root", default="data/external")
    args = parser.parse_args()
    corpus, data_root = Path(args.corpus), Path(args.data_root)

    ledger = pd.read_csv(corpus / "ledger.csv")
    ledger = ledger[ledger["status"] == "ok"]
    rows = []

    for _, run in ledger.iterrows():
        name = run["dataset_id"].rsplit("-", 1)[0]
        truth = pd.read_csv(data_root / name / "truth_adjacency.csv", index_col=0)
        pred = pd.read_csv(resolve_run_dir(run["run_dir"], corpus) / "adjacency.csv", index_col=0)
        method = "vae_augmented" if run["aux_strategy"] == "none" else "ivae_augmented"
        rows.append({**run.to_dict(), "dataset": name, "method": method, **score(pred, truth)})

    for dataset_id in ledger["dataset_id"].unique():
        name = dataset_id.rsplit("-", 1)[0]
        truth = pd.read_csv(data_root / name / "truth_adjacency.csv", index_col=0)
        for alpha in sorted(ledger.loc[ledger["dataset_id"] == dataset_id, "alpha"].unique()):
            pred = pc_on_observed(data_root / name / "data.csv", float(alpha))
            rows.append({"dataset_id": dataset_id, "dataset": name, "method": "pc_observed",
                         "alpha": alpha, **score(pred, truth)})

    results = pd.DataFrame(rows)
    out_path = corpus / "evaluation.csv"
    results.to_csv(out_path, index=False)
    print(f"wrote {out_path} ({len(results)} rows)\n")

    cols = ["skel_precision", "skel_recall", "skel_f1", "orient_accuracy", "n_pred_edges", "n_true_edges"]
    pd.set_option("display.width", 160)
    print(results.groupby(["dataset", "method"])[cols].mean().round(2))
    print()
    if "latent_strategy" in results:
        augmented = results[results["method"] != "pc_observed"]
        print(augmented.groupby("latent_strategy")[cols].mean().round(2))


if __name__ == "__main__":
    main()