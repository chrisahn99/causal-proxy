"""Réplication RQ3 Fisher-Z sur les graphes à hubs et modulaires réservés."""

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

from rq3_pilote_alignement import check, evaluate
from rq3_validation_alignement import make_summary


def plan(tasks):
    cases = [case for case in tasks("confirm", "core") if case["draw"] == 0]
    if len(cases) != 120 or len({(c["family"], c["d"], c["world"]) for c in cases}) != 120:
        raise ValueError("Le plan doit contenir 120 mondes réservés distincts")
    return cases


def replace_text(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                     dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            write(handle)
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    replace_text(path, lambda handle: json.dump(value, handle, indent=2, allow_nan=False))


def result_path(out, index):
    return out / "taches" / f"{index:03d}.json"


def run(out, index, case, fit, skeleton):
    result = result_path(out, index)
    if result.is_file():
        print(f"Résultat déjà publié : {result}", flush=True)
        return
    cache = out / "latents" / f'{case["task"]:04d}.npz'
    print(f'Tâche {index} : {case["family"]}, d={case["d"]}, monde={case["world"]}', flush=True)
    fit(case, cache)
    rows = list(evaluate(case, cache, skeleton))
    if len({(row["seed_index_a"], row["seed_index_b"]) for row in rows}) != 3:
        raise ValueError("L’évaluation doit contenir les trois paires d’iVAE")
    write_json(result, {"case": case, "rows": rows})
    print(f"Résultat publié : {result}", flush=True)


def summarize(out, cases, skeleton):
    rows = []
    for index, case in enumerate(cases):
        record = json.loads(result_path(out, index).read_text(encoding="utf-8"))
        if record["case"] != case:
            raise ValueError(f"Le plan et le résultat de la tâche {index} diffèrent")
        rows.extend(record["rows"])

    def write_csv(handle):
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary = make_summary(rows, cases)
    summary["parametres"].pop("mondes_exclus")
    summary["parametres"].update(
        phase="confirmation", familles=["hub", "modular"], alpha=skeleton.ALPHA,
        profondeur_max=skeleton.DEPTH, mondes_par_strate=30,
    )
    replace_text(out / "paires.csv", write_csv)
    write_json(out / "bilan.json", summary)
    for label, stats in summary["strates"].items():
        print(f'{label}: {stats["decision"]}, '
              f'couverture {stats["mondes_seuil_maintenu_hors_echantillon"]}/{stats["mondes"]}')
    print(f"Résultats : {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "run", "status", "summarize"))
    parser.add_argument("--kit", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--task", type=int)
    args = parser.parse_args()
    sys.path.insert(0, str(args.kit.resolve()))
    from design import fit, tasks
    import skeleton

    cases = plan(tasks)
    if args.command == "preflight":
        from chris_src.training import train_ivae

        assert callable(train_ivae)
        check(skeleton)
        print(f"{len(cases)} mondes, 30 par strate, trois paires par monde")
        return 0
    if args.out is None:
        parser.error("--out est obligatoire pour cette commande")
    if args.command == "run":
        if args.task is None or not 0 <= args.task < len(cases):
            parser.error("--task doit être un indice du tableau, compris entre 0 et 119")
        run(args.out, args.task, cases[args.task], fit, skeleton)
        return 0
    missing = [index for index in range(len(cases)) if not result_path(args.out, index).is_file()]
    print(f"{len(cases) - len(missing)}/{len(cases)} publiés. Manquants : {','.join(map(str, missing))}")
    if args.command == "summarize" and not missing:
        summarize(args.out, cases, skeleton)
    return int(bool(missing))


if __name__ == "__main__":
    raise SystemExit(main())
