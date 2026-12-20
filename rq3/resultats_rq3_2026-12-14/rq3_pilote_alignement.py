"""Pilote RQ3 sur les fichiers latents du kit Ruche, sans entraînement."""

import argparse
import csv
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np


THRESHOLD = .80


def quadratic(z, axis):
    return np.column_stack([np.ones(len(z))] +
                           [z[:, i] * z[:, j] for i in range(axis) for j in range(i, axis)])


def shear(z, weights, sign=1):
    result = z.copy()
    for axis, beta in enumerate(weights, start=1):
        result[:, axis] += sign * quadratic(z, axis) @ beta
    return result


def unshear(z, weights, sign=1):
    result = z.copy()
    for axis, beta in enumerate(weights, start=1):
        result[:, axis] -= sign * quadratic(result, axis) @ beta
    return result


def fit(a, b):
    dimensions = a.shape[1]
    ac, bc = a.mean(0), b.mean(0)
    sa, sb = a.std(0), b.std(0)
    if min(sa.min(), sb.min()) <= 1e-10:
        raise ValueError("Axe latent constant ou quasi constant")
    a_std, b_std = (a - ac) / sa, (b - bc) / sb
    linear, _, rank, _ = np.linalg.lstsq(a_std, b_std, rcond=None)
    if rank != dimensions or np.linalg.cond(linear) > 1e5:
        raise ValueError("Alignement affine singulier ou mal conditionné")
    aligned = a_std @ linear
    weights = [
        np.linalg.lstsq(quadratic(aligned, axis), b_std[:, axis] - aligned[:, axis], rcond=None)[0]
        for axis in range(1, dimensions)
    ]
    return ac, bc, sa, sb, linear, weights


def predict(model, data, kind, inverse=False):
    ac, bc, sa, sb, linear, weights = model
    sign = -1 if kind == "temoin" else 1
    if inverse:
        z = (data - bc) / sb
        z = unshear(z, weights, sign) if kind != "affine" else z
        return np.linalg.solve(linear.T, z.T).T * sa + ac
    z = ((data - ac) / sa) @ linear
    return (shear(z, weights, sign) if kind != "affine" else z) * sb + bc


def r2(actual, predicted):
    variance = ((actual - actual.mean(0)) ** 2).sum(0)
    errors = ((actual - predicted) ** 2).sum(0)
    return float(np.mean(1 - errors / variance))


def cross_validation(a, b):
    order = np.random.default_rng(20261212).permutation(len(a))
    folds = np.array_split(order, 5)
    models = []
    for idx in folds:
        train = np.setdiff1d(order, idx)
        models.append((idx, fit(a[train], b[train])))
    scores = {}
    for kind in ("affine", "triangulaire"):
        va, vb = np.empty_like(a), np.empty_like(b)
        for idx, model in models:
            va[idx] = predict(model, b[idx], kind, inverse=True)
            vb[idx] = predict(model, a[idx], kind)
        scores[kind] = (r2(b, vb), r2(a, va))
    return scores


def distance(a, b):
    return len(a ^ b) / max(1, len(a | b))


def signed_changes(base, other):
    return {(edge, "+") for edge in other - base} | {(edge, "-") for edge in base - other}


def graph_metrics(graph, truth):
    return 2 * len(graph & truth) / max(1, len(graph) + len(truth)), len(graph & truth) / max(1, len(truth))


def evaluate(case, path, skeleton):
    with np.load(path, allow_pickle=False) as archive:
        x, cal, test = (np.array(archive[key], dtype=float) for key in ("X", "iVAE_cal", "iVAE"))
        truth = set(zip(*np.nonzero(archive["B"])))
    if cal.ndim != 3 or len(cal) != 3 or test.shape != (3, len(x), cal.shape[2]):
        raise ValueError(f"{path} doit contenir trois iVAE évalués sur les mêmes lignes")
    x, test = x[:300], test[:, :300]
    if len(x) != 300 or len(cal[0]) < 100:
        raise ValueError(f"Jeu de calibration ou de reconstruction trop petit : {path}")

    def graph(z):
        return skeleton.pc(skeleton.ci_test(x, z, "fisher"), x.shape[1])[0]

    native = [graph(z) for z in test]
    for a, b in combinations(range(len(cal)), 2):
        metadata = {k: case[k] for k in ("family", "world", "d", "task", "draw")}
        metadata.update(seed_index_a=a, seed_index_b=b)
        try:
            scores = cross_validation(cal[a], cal[b])
            model = fit(cal[a], cal[b])
        except ValueError as exc:
            yield dict(metadata, status="invalid_alignment", reason=str(exc), qualifies=0)
            continue
        selected = max(scores, key=lambda kind: min(scores[kind]))
        initial = distance(native[a], native[b])
        actual = signed_changes(native[a], native[b])
        f1_a, recall_a = graph_metrics(native[a], truth)
        f1_b, recall_b = graph_metrics(native[b], truth)
        for kind in ("affine", "triangulaire", "temoin"):
            z = predict(model, test[a], kind)
            np.testing.assert_allclose(predict(model, z, kind, inverse=True), test[a], rtol=1e-7, atol=1e-7)
            result = graph(z)
            if kind == "affine" and result != native[a]:
                raise AssertionError(f"Le contrôle affine a modifié un squelette : {metadata}")
            flips = signed_changes(native[a], result)
            overlap = len(actual & flips)
            f1, recall = graph_metrics(result, truth)
            cv_forward, cv_inverse = scores.get(kind, ("", ""))
            yield dict(metadata, status="ok", variant=kind, selected=int(kind == selected),
                       qualifies=int(kind == selected and min(scores[selected]) >= THRESHOLD),
                       cv_r2_forward=cv_forward, cv_r2_inverse=cv_inverse,
                       test_r2_forward=r2(test[b], z),
                       test_r2_inverse=r2(test[a], predict(model, test[b], kind, inverse=True)),
                       jaccard_a_b=initial, jaccard_transformed_b=distance(result, native[b]),
                       gain_jaccard=initial - distance(result, native[b]),
                       natural_flips=len(actual), transformed_flips=len(flips), reproduced_flips=overlap,
                       flip_recall=overlap / len(actual) if actual else "",
                       flip_precision=overlap / len(flips) if flips else "",
                       f1_a=f1_a, recall_a=recall_a, f1_b=f1_b, recall_b=recall_b,
                       f1=f1, recall=recall)


def check(skeleton):
    rng = np.random.default_rng(45)
    a = rng.normal(size=(5000, 3))
    weights = [np.array([0., .5]), np.array([0., -.2, .15, .35])]
    b = shear(a, weights)
    np.testing.assert_allclose(unshear(b, weights), a, atol=1e-12)
    model = fit(a[:4000], b[:4000])
    affine = r2(b[4000:], predict(model, a[4000:], "affine"))
    nonlinear = r2(b[4000:], predict(model, a[4000:], "triangulaire"))
    if nonlinear <= .97 or nonlinear <= affine + .1:
        raise AssertionError(f"Contrôle positif : R² affine={affine:.3f}, triangulaire={nonlinear:.3f}")
    h = rng.normal(size=(1500, 3))
    x = h[:, [1]] + rng.normal(size=(len(h), 2)) * .7
    native = skeleton.pc(skeleton.ci_test(x, h, "fisher"), 2)[0]
    rotated = h @ np.array([[.6, -.8, 0.], [.8, .6, 0.], [0., 0., 1.]])
    assert skeleton.pc(skeleton.ci_test(x, rotated, "fisher"), 2)[0] == native
    changed = skeleton.pc(skeleton.ci_test(x, shear(h, [np.array([0., 1.]), weights[1]]), "fisher"), 2)[0]
    assert native != changed
    print(f"Contrôles réussis. R² affine={affine:.3f}, triangulaire={nonlinear:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", required=True, type=Path)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--check", action="store_true")
    options.add_argument("--latents", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.kit.resolve()))
    from design import tasks
    import skeleton

    check(skeleton)
    if args.check:
        return
    if args.out is None:
        parser.error("--out est obligatoire avec --latents")
    cases = [case for case in tasks("main", "core") if case["draw"] == 0 and case["world"] in (100, 101)]
    assert len(cases) == 8
    inputs = [(case, args.latents / f'{case["task"]:04d}.npz') for case in cases]
    missing = [str(path) for _, path in inputs if not path.is_file()]
    if missing:
        parser.error("Fichiers latents manquants : " + ", ".join(missing))
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for case, path in inputs:
        rows.extend(evaluate(case, path, skeleton))
        print(f'{case["family"]}, d={case["d"]}, monde={case["world"]} terminé', flush=True)
    with (args.out / "paires.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    qualified = [row for row in rows if row["qualifies"]]
    worlds = {(row["family"], row["d"], row["world"]) for row in qualified}
    summary = dict(paires_attendues=24, paires_qualifiees=len(qualified), mondes=len(cases),
                   mondes_avec_paire_qualifiee=len(worlds), seuil_r2_cv=THRESHOLD,
                   go_technique=len(worlds) >= 4, numpy=np.__version__, alpha=skeleton.ALPHA,
                   profondeur_max=skeleton.DEPTH, n_pc=300, indices=[case["task"] for case in cases])
    (args.out / "bilan.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
