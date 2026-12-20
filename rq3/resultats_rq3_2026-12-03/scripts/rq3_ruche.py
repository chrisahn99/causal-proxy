"""One reproducible RQ3 world per Slurm task, with graph-wise and pair-wise outputs."""

import argparse
import csv
import gzip
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from cei_ivae.proxy import CITester, leakage, pc_always
from rq3_pilot import FixedProxy, R2_TOLERANCE, fit_neural, r2_per_factor, simulate


TARGETS = (0.40, 0.70, 0.90)
SAMPLES_PER_ENV = 500
TEST_ROWS = 300
ALPHA = 0.01
MAX_K = 3


def write_rows(path, rows):
    rows = iter(rows)
    first = next(rows)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def compare_models(models, predictions):
    selected = [i for i, row in enumerate(models) if row["method"] in ("pca", "vae", "ivae")
                and row["status"] == "ok"]
    edges = np.asarray([predictions[i] for i in selected], dtype=np.int32)
    shared = edges @ edges.T
    totals = edges.sum(axis=1)
    for i, j in combinations(range(len(selected)), 2):
        a, b = models[selected[i]], models[selected[j]]
        names = [f"r2_h{k}" for k in (1, 2, 3)]
        gaps = [abs(a[name] - b[name]) for name in names]
        both = int(shared[i, j])
        a_only, b_only = int(totals[i]) - both, int(totals[j]) - both
        union = both + a_only + b_only
        yield {
            "model_a": a["model_id"], "model_b": b["model_id"],
            "method_a": a["method"], "method_b": b["method"],
            "same_family": int(a["method"] == b["method"]),
            "pair_r2_mean": (a["r2_mean"] + b["r2_mean"]) / 2,
            "pair_r2_min": min(a["r2_min"], b["r2_min"]),
            **{f"r2_gap_h{k}": gap for k, gap in enumerate(gaps, 1)},
            "max_r2_gap": max(gaps), "matched_per_factor": int(max(gaps) <= R2_TOLERANCE),
            "both_present": both, "a_only": a_only, "b_only": b_only,
            "neither_present": edges.shape[1] - union,
            "edge_disagreements": a_only + b_only,
            "jaccard_distance": (a_only + b_only) / union if union else 0.0,
        }


def linear_world(nodes, seed, n_models, epochs, out):
    x, h, u, train, test, links, hidden_links = simulate(seed, nodes, SAMPLES_PER_ENV, TEST_ROWS)
    scaler = StandardScaler().fit(x[train])
    x_train, x_test = scaler.transform(x[train]), scaler.transform(x[test])
    h_test = h[test]
    i, j = np.triu_indices(nodes, 1)
    direct = (links[i, j] != 0) | (links[j, i] != 0)
    parents = (hidden_links != 0).astype(int)
    shared = (parents.T @ parents)[i, j]
    confounded_only = (shared > 0) & ~direct
    truth = SimpleNamespace(D=links != 0, H=h_test)
    models, predictions = [], []

    def evaluate(model_id, method, z, model_seed=None, epoch=None, target=None, error=""):
        r2 = [None] * 3
        pred = None
        tp = fp = fn = tn = confounded_fp = shared_tp = f1 = tests = None
        leak = {}
        if not error:
            provider = None if z is None else FixedProxy(z)
            if provider is not None:
                if not np.isfinite(z).all() or np.linalg.matrix_rank(z - z.mean(0)) < 3:
                    raise ValueError(f"Invalid or rank-deficient latent block for {model_id}")
                r2 = r2_per_factor(h_test, z)
                leak = leakage(truth, x_test, provider, seed=seed)
            tester = CITester(x_test, provider, method="fisherz")
            graph = pc_always(tester, alpha=ALPHA, max_k=MAX_K, footprints=False, orient_edges=False)
            pred = graph.adj[i, j].astype(bool)
            tp, fp, fn, tn = map(np.count_nonzero, (pred & direct, pred & ~direct, ~pred & direct, ~pred & ~direct))
            confounded_fp = np.count_nonzero(pred & confounded_only)
            shared_tp = np.count_nonzero(pred & direct & (shared > 0))
            f1 = 2 * tp / (2 * tp + fp + fn)
            tests = tester.n_tests
        models.append({
            "model_id": model_id, "method": method, "model_seed": model_seed, "best_epoch": epoch,
            "r2_target": target, "status": "failed" if error else "ok", "error": error,
            **{f"r2_h{k}": score for k, score in enumerate(r2, 1)},
            "r2_mean": np.mean(r2) if r2[0] is not None else None,
            "r2_min": min(r2) if r2[0] is not None else None,
            "leak_edges": leak.get("leak_edges"), "leak_nonadj": leak.get("leak_nonadj"),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "f1": f1,
            "confounded_only_linked": confounded_fp, "direct_and_confounded_kept": shared_tp, "ci_tests": tests,
        })
        predictions.append(pred)

    evaluate("x_only", "x_only", None)
    evaluate("oracle", "oracle", h_test)
    noise = np.random.default_rng([seed, 2107]).normal(size=h_test.shape)
    for target in TARGETS:
        z = np.sqrt(target) * h_test + np.sqrt(1 - target) * noise
        evaluate(f"oracle_r2_{target:.2f}", "noisy_oracle", z, target=target)
    pca = PCA(n_components=3, svd_solver="full").fit(x_train)
    evaluate("pca", "pca", pca.transform(x_test))
    for model_seed in range(n_models):
        for method, aux in (("vae", u[:, :0]), ("ivae", u)):
            model_id = f"{method}_{model_seed:03d}"
            try:
                z, epoch = fit_neural(x_train, x_test, aux[train], aux[test], 3, model_seed, epochs)
                evaluate(model_id, method, z, model_seed=model_seed, epoch=epoch)
            except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
                print(f"{model_id}: {error}", flush=True)
                evaluate(model_id, method, None, model_seed=model_seed, error=f"{type(error).__name__}: {error}")
        if (model_seed + 1) % 10 == 0:
            print(f"Finished {model_seed + 1}/{n_models} VAE+iVAE seed pairs", flush=True)

    write_rows(out / "models.csv", models)
    valid = [idx for idx, row in enumerate(models) if row["status"] == "ok"]
    write_rows(out / "edges.csv.gz", (
        {"node_a": f"X{a + 1}", "node_b": f"X{b + 1}", "true_edge": int(direct[col]),
         "shared_hidden_causes": int(shared[col]), "weight_a_to_b": links[a, b], "weight_b_to_a": links[b, a],
         **{models[row]["model_id"]: int(predictions[row][col]) for row in valid}}
        for col, (a, b) in enumerate(zip(i, j))
    ))
    n_learned = sum(models[idx]["method"] in ("pca", "vae", "ivae") for idx in valid)
    if n_learned >= 2:
        write_rows(out / "comparisons.csv.gz", compare_models(models, predictions))
    np.savez_compressed(out / "truth.npz", links=links, hidden_links=hidden_links, train_rows=train, test_rows=test)
    return {"graphs_planned": len(models), "graphs_ok": len(valid), "failed_models": len(models) - len(valid),
            "comparisons": n_learned * (n_learned - 1) // 2, "target_r2": TARGETS,
            "r2_tolerance": R2_TOLERANCE, "train_rows": len(train), "test_rows": len(test),
            "alpha": ALPHA, "max_x_conditioning": MAX_K, "test_env": "A"}


def nonlinear_probe(seed, out, rows=150):
    # A common-cause motif with no direct edge between X1 and X2.
    rng = np.random.default_rng([seed, 441])
    h = rng.normal(size=(rows, 1))
    x = h + rng.normal(scale=0.5, size=(len(h), 2))
    data = []
    for method in ("fisherz", "kci"):
        for kind, z in (("oracle", h), ("oracle_cubic", h ** 3)):
            np.random.seed(seed)
            p = CITester(x, FixedProxy(z), method=method, seed=seed).test_pair(0, 1)
            data.append({"test": method, "proxy": kind, "node_a": "X1", "node_b": "X2", "n": len(h),
                         "pvalue": p, "alpha": ALPHA, "keep_at_this_test": int(p <= ALPHA)})
    write_rows(out / "ci_probe.csv", data)
    return {"tests": len(data), "failed_models": 0, "test_rows": len(h), "alpha": ALPHA}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("linear", "probe"))
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()
    limit = 20 if args.stage == "linear" else 3
    if args.task not in range(limit) or min(args.models, args.epochs) < 1:
        parser.error(f"task must be in 0..{limit - 1}; models and epochs must be positive")
    stage = args.out / args.stage
    stage.mkdir(parents=True, exist_ok=True)
    destination = stage / f"task_{args.task:02d}"
    config = {"stage": args.stage, "task": args.task}
    if args.stage == "linear":
        config.update(models_per_family=args.models, max_epochs=args.epochs)
    if destination.exists():
        saved = json.loads((destination / "complete.json").read_text(encoding="utf-8"))
        if any(saved[key] != value for key, value in config.items()):
            raise SystemExit(f"Existing task has different settings: {destination}. Choose a new output directory.")
        print(f"Already complete: {destination}")
        return
    torch.set_num_threads(1)
    with TemporaryDirectory(prefix=f".task_{args.task:02d}_", dir=stage) as temporary:
        work = Path(temporary)
        if args.stage == "linear":
            nodes, seed = (10 if args.task < 10 else 30), args.task % 10
            data = linear_world(nodes, seed, args.models, args.epochs, work)
            data.update(nodes=nodes, world_seed=seed)
        else:
            data = nonlinear_probe(args.task, work)
        data.update(config, torch_version=str(torch.__version__), numpy_version=np.__version__)
        (work / "complete.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        work.rename(destination)
    print(f"Wrote {destination}: {data}", flush=True)


if __name__ == "__main__":
    main()
