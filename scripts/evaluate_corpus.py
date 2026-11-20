"""Evaluate a graph corpus against the known truth (experiments 1, 2 and 3).

For each run of the ledger, compare the observed-variable subgraph with
<data-root>/<dataset name>/truth_adjacency.csv, and add three reference methods
per dataset and per alpha:
  pc_observed : PC on the observed variables only (floor)
  oracle_pc   : PC on [observed, true hidden H], H in an earlier tier (ceiling),
                only when hidden.csv exists
Corpus runs are labelled vae_augmented (aux strategy "none") or ivae_augmented.

Metrics:
  skeleton precision / recall / F1, orientation accuracy (undirected edges left
  by PC are not counted as errors), spurious_rate (share of confounded pairs that
  are wrongly linked, lower is better), mcc_hidden (latents vs true H, needs
  save_latents: true in the grid).

Adjacency convention: A[i, j] = 1, A[j, i] = 0 means i -> j; both 1 means i - j.

Usage:
  python scripts/evaluate_corpus.py --corpus results/graph_corpus_masked
  python scripts/evaluate_corpus.py --corpus results/graph_corpus_env
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from causallearn.search.ConstraintBased.PC import pc
from scipy.optimize import linear_sum_assignment

DEFAULT_ROOTS = ["data/external", "data/masked", "data/environments"]
METRICS = ["skel_precision", "skel_recall", "skel_f1", "orient_accuracy",
           "spurious_rate", "mcc_hidden", "n_pred_edges", "n_true_edges"]


# ---------- graph scoring ----------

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


def score(pred_adj, true_adj, pairs):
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
    spurious = sum(frozenset(p) in pred_skel for p in pairs)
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
        "n_confounded_pairs": len(pairs),
        "spurious_found": spurious,
        "spurious_rate": safe_ratio(spurious, len(pairs)),
    }


# ---------- reference methods ----------

def standardize(frame):
    return ((frame - frame.mean()) / frame.std()).to_numpy()


def causallearn_to_adjacency(G, names):
    # causal-learn: G[j, i] = 1 and G[i, j] = -1 means i -> j; both -1 means i - j
    A = np.zeros((len(names), len(names)), dtype=int)
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j and ((G[j, i] == 1 and G[i, j] == -1) or (G[i, j] == -1 and G[j, i] == -1)):
                A[i, j] = 1
    return pd.DataFrame(A, index=names, columns=names)


def pc_observed(observed, alpha):
    G = pc(standardize(observed), alpha, "fisherz", show_progress=False).G.graph
    return causallearn_to_adjacency(G, list(observed.columns))


def pc_oracle(observed, hidden, alpha):
    data = pd.concat([hidden.add_prefix("hidden_"), observed], axis=1)
    names = list(data.columns)
    n_hidden = hidden.shape[1]
    try:
        from causallearn.graph.GraphNode import GraphNode
        from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
        knowledge = BackgroundKnowledge()
        for i in range(len(names)):
            knowledge.add_node_to_tier(GraphNode(f"X{i + 1}"), 0 if i < n_hidden else 1)
        G = pc(standardize(data), alpha, "fisherz", background_knowledge=knowledge,
               show_progress=False).G.graph
    except Exception as error:  # fall back to PC without tiers
        print(f"  oracle without tiers ({error})")
        G = pc(standardize(data), alpha, "fisherz", show_progress=False).G.graph
    full = causallearn_to_adjacency(G, names)
    return full.loc[list(observed.columns), list(observed.columns)]


def mean_corr_coef(true, estimated):
    k = true.shape[1]
    corr = np.abs(np.corrcoef(true.T, estimated.T)[:k, k:])
    corr = np.nan_to_num(corr)
    rows, cols = linear_sum_assignment(-corr)
    return float(corr[rows, cols].mean())


def latents_mcc(run_dir, hidden):
    path = run_dir / "latents.npz"
    if hidden is None or not path.exists():
        return np.nan
    archive = np.load(path, allow_pickle=True)
    for key in archive.files:
        Z = archive[key]
        if Z.ndim == 2 and Z.shape[0] == len(hidden) and Z.shape[1] >= 1:
            return mean_corr_coef(hidden.to_numpy(), Z)
    return np.nan


# ---------- dataset helpers ----------

class DatasetInfo:
    def __init__(self, folder):
        self.folder = folder
        self.truth = pd.read_csv(folder / "truth_adjacency.csv", index_col=0)
        self.truth.index = self.truth.index.astype(str)
        self.truth.columns = self.truth.columns.astype(str)
        data = pd.read_csv(folder / "data.csv")
        data.columns = data.columns.astype(str)
        self.observed = data[list(self.truth.columns)]
        hidden_path = folder / "hidden.csv"
        self.hidden = pd.read_csv(hidden_path) if hidden_path.exists() else None
        conf_path = folder / "confounding.json"
        self.info = json.loads(conf_path.read_text(encoding="utf-8")) if conf_path.exists() else {}
        self.info.setdefault("experiment", "external")
        self.pairs = self.info.get("confounded_pairs", [])

    def tags(self):
        keys = ["experiment", "source_dataset", "regime", "n_envs", "mechanism", "hidden_is_root"]
        return {k: self.info[k] for k in keys if k in self.info}


def find_folder(name, roots):
    for root in roots:
        folder = Path(root) / name
        if (folder / "truth_adjacency.csv").exists():
            return folder
    raise FileNotFoundError(f"no truth for dataset {name} in {roots}")


def resolve_run_dir(run_dir, corpus):
    path = Path(run_dir)
    for candidate in (path, corpus / path, corpus / "graphs" / path):
        if (candidate / "adjacency.csv").exists():
            return candidate
    raise FileNotFoundError(f"adjacency.csv not found for {run_dir}")


# ---------- main ----------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--data-roots", nargs="+", default=DEFAULT_ROOTS)
    parser.add_argument("--no-baselines", action="store_true")
    args = parser.parse_args()
    corpus = Path(args.corpus)

    ledger = pd.read_csv(corpus / "ledger.csv")
    ledger = ledger[ledger["status"] == "ok"]
    cache, rows = {}, []

    def dataset(dataset_id):
        name = dataset_id.rsplit("-", 1)[0]
        if name not in cache:
            cache[name] = DatasetInfo(find_folder(name, args.data_roots))
        return name, cache[name]

    for _, run in ledger.iterrows():
        name, ds = dataset(run["dataset_id"])
        run_dir = resolve_run_dir(run["run_dir"], corpus)
        pred = pd.read_csv(run_dir / "adjacency.csv", index_col=0)
        pred.index = pred.index.astype(str)
        pred.columns = pred.columns.astype(str)
        method = "vae_augmented" if run["aux_strategy"] == "none" else "ivae_augmented"
        rows.append({**run.to_dict(), "dataset": name, "method": method, **ds.tags(),
                     **score(pred, ds.truth, ds.pairs), "mcc_hidden": latents_mcc(run_dir, ds.hidden)})

    if not args.no_baselines:
        for dataset_id in ledger["dataset_id"].unique():
            name, ds = dataset(dataset_id)
            for alpha in sorted(ledger.loc[ledger["dataset_id"] == dataset_id, "alpha"].unique()):
                base = {"dataset_id": dataset_id, "dataset": name, "alpha": alpha, **ds.tags()}
                rows.append({**base, "method": "pc_observed",
                             **score(pc_observed(ds.observed, float(alpha)), ds.truth, ds.pairs)})
                if ds.hidden is not None:
                    rows.append({**base, "method": "oracle_pc", "mcc_hidden": 1.0,
                                 **score(pc_oracle(ds.observed, ds.hidden, float(alpha)), ds.truth, ds.pairs)})

    results = pd.DataFrame(rows)
    out_path = corpus / "evaluation.csv"
    results.to_csv(out_path, index=False)
    print(f"wrote {out_path} ({len(results)} rows)\n")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    cols = [c for c in METRICS if c in results]
    order = ["pc_observed", "vae_augmented", "ivae_augmented", "oracle_pc"]
    results["method"] = pd.Categorical(results["method"], categories=order, ordered=True)

    print("=== by experiment and method ===")
    print(results.groupby(["experiment", "method"], observed=True)[cols].mean().round(2), "\n")

    if "regime" in results and results["regime"].notna().any():
        env = results[results["regime"].notna()]
        print("=== environments: regime x number of environments x method ===")
        print(env.groupby(["regime", "n_envs", "method"], observed=True)
              [["spurious_rate", "skel_recall", "skel_f1", "mcc_hidden"]].mean().round(2), "\n")

    if "latent_strategy" in results:
        augmented = results[results["method"].isin(["vae_augmented", "ivae_augmented"])]
        print("=== augmented runs by latent strategy ===")
        print(augmented.groupby(["method", "latent_strategy"], observed=True)[cols].mean().round(2))


if __name__ == "__main__":
    main()
