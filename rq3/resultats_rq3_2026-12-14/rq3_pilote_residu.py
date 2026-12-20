"""Rejeu Fisher-Z et réintroduction du résidu entre iVAE sur 12 mondes."""

import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from rq3_confirmation_alignement import replace_text, write_json
from rq3_pilote_alignement import (
    THRESHOLD, check, cross_validation, distance, fit, graph_metrics, predict, r2, signed_changes,
)


N_PC = 300
DOSES = (.25, .50, .75, 1.)
PRIMARY = .50
PERMUTATIONS = 9


def plan(tasks):
    cases = [case for case in tasks("main", "core")
             if case["draw"] == 0 and case["world"] in (102, 103, 104)]
    if len(cases) != 12:
        raise ValueError(f"12 mondes attendus, {len(cases)} trouvés")
    return cases


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))

    def write(handle):
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    replace_text(path, write)


def projection_diagnostics(x, z_start, z_target):
    centered = x - x.mean(0)

    def basis(z, conditioning):
        controls = np.column_stack((z - z.mean(0), centered[:, conditioning]))
        norms = np.linalg.norm(controls, axis=0)
        if np.any(norms == 0):
            raise ValueError("Axe constant dans le bloc de conditionnement")
        q, singular, _ = np.linalg.svd(controls / norms, full_matrices=False)
        tol = singular[0] * max(controls.shape) * np.finfo(float).eps
        if np.any(singular <= tol):
            raise ValueError("Bloc de conditionnement singulier dans le rejeu")
        residual_norm = np.linalg.norm(centered - q @ (q.T @ centered), axis=0)
        return q, residual_norm, float(singular[0] / singular[-1])

    @lru_cache(maxsize=2048)
    def compare(conditioning):
        qa, norma, conda = basis(z_start, conditioning)
        qb, normb, condb = basis(z_target, conditioning)
        # ||P_A-P_B||_2 is the largest sine of the principal angles for equal ranks.
        gap = np.linalg.norm(qb - qa @ (qa.T @ qb), ord=2)
        return float(gap), norma, normb, conda, condb

    return compare


def replay(x, blocks, tests, traces, skeleton):
    keys = sorted(set.union(*(set(trace) for trace in traces)),
                  key=lambda key: (len(key[2]), key))
    project = projection_diagnostics(x, blocks[1], blocks[2])
    first_common = True
    for i, j, s in keys:
        key = i, j, s
        values = [test(*key) for test in tests]
        native, aligned, target = values
        dof = len(x) - aligned[2] - 3
        critical = float(np.tanh(skeleton.ndtri(1 - skeleton.ALPHA / 2) / np.sqrt(dof)))
        visited = [int(key in trace) for trace in traces]
        flip = int((aligned[0] < skeleton.ALPHA) != (target[0] < skeleton.ALPHA))
        first = int(flip and visited[1] and visited[2] and first_common)
        if first:
            first_common = False
        gap, norma, normb, conda, condb = project(s)
        yield dict(i=i, j=j, S=":".join(map(str, s)), p_a=native[0], p_aligned=aligned[0],
                   p_b=target[0], r_aligned=aligned[1], r_b=target[1], r_crit=critical,
                   margin_aligned=abs(abs(aligned[1]) - critical), abs_delta_r=abs(target[1] - aligned[1]),
                   visited_A=visited[0], visited_T=visited[1], visited_B=visited[2],
                   flip_T_B=flip, first_common_flip_T_B=first, projector_gap=gap,
                   residual_norm_T=min(norma[i], norma[j]), residual_norm_B=min(normb[i], normb[j]),
                   cond_T=conda, cond_B=condb)


def edge_row(start, endpoint, current, truth):
    target_changes = signed_changes(start, endpoint)
    observed_changes = signed_changes(start, current)
    reproduced = len(target_changes & observed_changes)
    f1, recall = graph_metrics(current, truth)
    return dict(n_target_flips=len(target_changes), n_observed_flips=len(observed_changes),
                n_reproduced=reproduced,
                fraction_reproduced=reproduced / len(target_changes) if target_changes else None,
                precision_flips=reproduced / len(observed_changes) if observed_changes else None,
                gain_jaccard=distance(start, endpoint) - distance(current, endpoint),
                f1=f1, recall=recall)


def run(case, path, out, index, skeleton):
    task = out / f"monde_{index:02d}"
    if (task / "resultat.json").is_file():
        print(f"Résultats déjà publiés dans {task}")
        return
    with np.load(path, allow_pickle=False) as archive:
        x = np.asarray(archive["X"][:N_PC], dtype=float)
        cal = np.asarray(archive["iVAE_cal"], dtype=float)
        z = np.asarray(archive["iVAE"][:, :N_PC], dtype=float)
        b = archive["B"]
        truth = {tuple(sorted((int(i), int(j)))) for i, j in zip(*np.nonzero(b)) if i != j}
    if x.shape != (N_PC, case["d"]) or len(cal) != 3 or z.shape != (3, N_PC, cal.shape[-1]):
        raise ValueError(f"Dimensions inattendues pour {path}")
    task.mkdir(parents=True, exist_ok=True)

    def pc(view):
        ci = skeleton.ci_test(x, view, "fisher")
        edges, trace = skeleton.pc(ci, x.shape[1])
        return ci, edges, trace

    native = [pc(view) for view in z]
    pairs, doses = [], []
    with gzip.open(task / "rejeu.csv.gz", "wt", encoding="utf-8", newline="") as handle:
        writer = None
        for a, b_index in combinations(range(len(cal)), 2):
            metadata = dict(family=case["family"], d=case["d"], world=case["world"], a=a, b=b_index)
            try:
                scores = cross_validation(cal[a], cal[b_index])
                kind = max(scores, key=lambda variant: min(scores[variant]))
                model = fit(cal[a], cal[b_index])
            except ValueError as exc:
                pairs.append(dict(metadata, qualified=0, status=str(exc)))
                continue
            aligned = predict(model, z[a], kind)
            target = z[b_index]
            qualifies = min(scores[kind]) >= THRESHOLD
            item = dict(metadata, status="ok", variant=kind, qualified=int(qualifies),
                        cv_r2_min=min(scores[kind]), test_r2_forward=r2(target, aligned),
                        test_r2_inverse=r2(z[a], predict(model, target, kind, inverse=True)),
                        jaccard_a_b=distance(native[a][1], native[b_index][1]))
            pairs.append(item)
            if not qualifies:
                continue
            np.testing.assert_allclose(predict(model, aligned, kind, inverse=True), z[a], atol=1e-7, rtol=1e-7)
            middle = pc(aligned)
            if kind == "affine" and native[a][1] != middle[1]:
                raise AssertionError(f"Le contrôle affine a modifié un squelette : {metadata}")
            start_edges, end_edges = middle[1], native[b_index][1]
            residual = target - aligned
            np.testing.assert_allclose(aligned + residual, target, atol=1e-12, rtol=1e-12)
            tests = [native[a][0], middle[0], native[b_index][0]]
            traces = [native[a][2], middle[2], native[b_index][2]]
            for entry in replay(x, [z[a], aligned, target], tests, traces, skeleton):
                row = dict(metadata, **entry)
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
            rng = np.random.default_rng([20261214, case["task"], a, b_index])
            for rep in range(PERMUTATIONS + 1):
                perturbation = residual if rep == 0 else residual[rng.permutation(len(x))]
                for dose in DOSES:
                    if dose == 1 and rep == 0:
                        edges = end_edges
                    else:
                        edges = pc(aligned + dose * perturbation)[1]
                    doses.append(dict(metadata, variant=kind, dose=dose, repetition=rep,
                                      condition="reel" if rep == 0 else "permute",
                                      **edge_row(start_edges, end_edges, edges, truth)))
    write_json(task / "resultat.json", {"case": case, "pairs": pairs, "doses": doses})
    print(f'{case["family"]}, d={case["d"]}, monde={case["world"]} publié dans {task}', flush=True)


def aggregate(out, cases):
    pairs, doses = [], []
    for index, case in enumerate(cases):
        record = json.loads((out / f"monde_{index:02d}" / "resultat.json").read_text(encoding="utf-8"))
        if case != record["case"]:
            raise ValueError(f"Plan différent pour le monde {index}")
        pairs.extend(record["pairs"])
        doses.extend(record["doses"])
    write_csv(out / "paires.csv", pairs)
    write_csv(out / "doses.csv", doses)
    by_pair = defaultdict(list)
    for row in doses:
        if row["fraction_reproduced"] is not None:
            key = tuple(row[name] for name in ("family", "d", "world", "a", "b", "dose"))
            by_pair[key].append(row)
    by_world = defaultdict(list)
    for (family, d, world, _, _, dose), rows in by_pair.items():
        real = next(row for row in rows if row["condition"] == "reel")
        controls = [row for row in rows if row["condition"] == "permute"]
        assert len(controls) == PERMUTATIONS
        by_world[family, d, world, dose].append(
            (real["fraction_reproduced"], np.mean([r["fraction_reproduced"] for r in controls]),
             real["gain_jaccard"], np.mean([r["gain_jaccard"] for r in controls])))
    worlds = []
    for (family, d, world, dose), values in sorted(by_world.items()):
        frac, frac_control, gain, gain_control = map(float, np.mean(values, axis=0))
        worlds.append(dict(family=family, d=d, world=world, dose=dose, pairs=len(values),
                           fraction_reelle=frac, fraction_temoin=frac_control,
                           ecart_fraction=frac-frac_control, gain_jaccard=gain,
                           gain_jaccard_temoin=gain_control, ecart_jaccard=gain-gain_control))
    write_csv(out / "mondes_doses.csv", worlds)
    primary = [row for row in worlds if row["dose"] == PRIMARY]
    strata = {}
    for family, d in sorted({(case["family"], case["d"]) for case in cases}):
        eligible = [row for row in pairs if row["family"] == family and row["d"] == d and row["qualified"]]
        group = [row for row in primary if row["family"] == family and row["d"] == d]
        strata[f"{family}_{d}"] = dict(
            mondes_prevus=sum(case["family"] == family and case["d"] == d for case in cases),
            paires_qualifiees=len(eligible), mondes_avec_basculements=len(group),
            ecart_fraction_par_monde=[row["ecart_fraction"] for row in group],
            ecart_jaccard_par_monde=[row["ecart_jaccard"] for row in group],
            ecart_fraction_moyen=float(np.mean([row["ecart_fraction"] for row in group])) if group else None,
        )
    write_json(out / "bilan.json", dict(
        phase="pilote exploratoire", mondes=len(cases), n_pc=N_PC, permutations=PERMUTATIONS,
        qualification_r2_cv=THRESHOLD, dose_principale=PRIMARY,
        note="Le point réel à dose 1 est l’extrémité imposée. L’interprétation porte sur les doses intermédiaires.",
        strates=strata))
    print((out / "bilan.json").read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "run", "status", "summarize"))
    parser.add_argument("--kit", required=True, type=Path)
    parser.add_argument("--latents", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--task", type=int)
    args = parser.parse_args()
    sys.path.insert(0, str(args.kit.resolve()))
    from design import tasks
    import skeleton
    cases = plan(tasks)
    if args.command in ("preflight", "run"):
        if args.latents is None:
            parser.error("--latents est obligatoire")
        inputs = [args.latents / f'{case["task"]:04d}.npz' for case in cases]
        if args.command == "preflight":
            missing = [str(path) for path in inputs if not path.is_file()]
            if missing:
                parser.error("Archives manquantes : " + ", ".join(missing))
            check(skeleton)
            print(f"{len(inputs)} archives disponibles, trois paires par monde")
            return 0
    if args.out is None:
        parser.error("--out est obligatoire")
    if args.command == "run":
        if args.task is None or not 0 <= args.task < len(cases):
            parser.error("--task doit être entre 0 et 11")
        run(cases[args.task], inputs[args.task], args.out, args.task, skeleton)
        return 0
    missing = [i for i in range(len(cases)) if not (args.out / f"monde_{i:02d}" / "resultat.json").is_file()]
    print(f"{len(cases) - len(missing)}/12 publiés. Manquants : {','.join(map(str, missing))}")
    if args.command == "summarize" and not missing:
        aggregate(args.out, cases)
    return int(bool(missing))


if __name__ == "__main__":
    raise SystemExit(main())
