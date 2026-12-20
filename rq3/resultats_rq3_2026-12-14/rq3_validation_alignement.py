"""Validation RQ3 sur les 72 mondes main tenus à part du pilote."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from rq3_pilote_alignement import THRESHOLD, check, evaluate


MIN_GAIN = 0.10
MIN_COVERAGE = 0.50
BOOTSTRAP_REPS = 5000


def world_key(row):
    return row["family"], row["d"], row["world"]


def pair_key(row):
    return row["task"], row["seed_index_a"], row["seed_index_b"]


def bootstrap_worlds(groups, rng):
    means = np.array([np.mean(values) for _, values in sorted(groups.items())])
    if not len(means):
        return None
    result = {"mean": float(means.mean()), "low": None, "high": None, "worlds": len(means)}
    if len(means) >= 2:
        samples = rng.choice(means, size=(BOOTSTRAP_REPS, len(means)), replace=True)
        result["low"], result["high"] = np.quantile(samples.mean(axis=1), [.025, .975]).tolist()
    return result


def summarize(rows, cases, rng):
    qualified = [row for row in rows if row["qualifies"]]
    witness = {pair_key(row): row for row in rows if row.get("variant") == "temoin"}
    gains, over_witness, flips = (defaultdict(list) for _ in range(3))
    confirmed = set()
    for row in qualified:
        key = world_key(row)
        control = witness[pair_key(row)]
        gains[key].append(row["gain_jaccard"])
        over_witness[key].append(row["gain_jaccard"] - control["gain_jaccard"])
        if row["natural_flips"]:
            flips[key].append(row["flip_recall"] - control["flip_recall"])
        if min(row["test_r2_forward"], row["test_r2_inverse"]) >= THRESHOLD:
            confirmed.add(key)
    stats = {
        "gain_jaccard": bootstrap_worlds(gains, rng),
        "gain_jaccard_vs_temoin": bootstrap_worlds(over_witness, rng),
        "fraction_basculements_reproduits_vs_temoin": bootstrap_worlds(flips, rng),
    }
    main = stats["gain_jaccard"]
    edge = stats["fraction_basculements_reproduits_vs_temoin"]
    if len(confirmed) / len(cases) < MIN_COVERAGE:
        decision = "attente_couverture"
    elif main is None or main["low"] is None:
        decision = "attente_precision"
    elif (main["mean"] >= MIN_GAIN and main["low"] > 0
          and edge is not None and edge["low"] is not None and edge["low"] > 0):
        decision = "candidat_diagnostic_positif"
    elif main["high"] < MIN_GAIN:
        decision = "candidat_diagnostic_limite"
    else:
        decision = "attente_precision"
    return dict(
        mondes=len(cases), paires_attendues=3 * len(cases),
        paires_qualifiees=len(qualified), mondes_qualifies_calibration=len(gains),
        mondes_seuil_maintenu_hors_echantillon=len(confirmed),
        paires_alignement_invalide=sum(row["status"] == "invalid_alignment" for row in rows),
        basculements_naturels=sum(row["natural_flips"] for row in qualified),
        basculements_reproduits=sum(row["reproduced_flips"] for row in qualified),
        basculements_reproduits_temoin=sum(witness[pair_key(row)]["reproduced_flips"] for row in qualified),
        decision=decision, **stats,
    )


def make_summary(rows, cases):
    rng = np.random.default_rng(20261213)
    strata = {}
    for family, d in sorted({(case["family"], case["d"]) for case in cases}):
        group = [row for row in rows if (row["family"], row["d"]) == (family, d)]
        worlds = [case for case in cases if (case["family"], case["d"]) == (family, d)]
        strata[f"{family}_{d}"] = summarize(group, worlds, rng)
    return {
        "parametres": dict(seuil_r2_cv=THRESHOLD, couverture_minimale_mondes=MIN_COVERAGE,
                          effet_minimal_jaccard=MIN_GAIN, bootstrap_mondes=BOOTSTRAP_REPS,
                          test="fisher", n_pc=300, draw=0, mondes_exclus=[100, 101]),
        "global_descriptif": summarize(rows, cases, rng),
        "strates": strata,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", required=True, type=Path)
    parser.add_argument("--latents", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.kit.resolve()))
    from design import tasks
    import skeleton

    check(skeleton)
    cases = [case for case in tasks("main", "core")
             if case["draw"] == 0 and case["world"] not in (100, 101)]
    if len(cases) != 72:
        raise ValueError(f"Le plan de validation doit contenir 72 mondes, obtenu : {len(cases)}")
    inputs = [(case, args.latents / f'{case["task"]:04d}.npz') for case in cases]
    missing = [str(path) for _, path in inputs if not path.is_file()]
    if missing:
        parser.error("Fichiers latents manquants : " + ", ".join(missing))
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, (case, path) in enumerate(inputs, 1):
        rows.extend(evaluate(case, path, skeleton))
        print(f'{index}/72 {case["family"]}, d={case["d"]}, monde={case["world"]}', flush=True)
    with (args.out / "paires.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    summary = make_summary(rows, cases)
    summary["parametres"].update(alpha=skeleton.ALPHA, profondeur_max=skeleton.DEPTH)
    (args.out / "bilan.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for name, result in summary["strates"].items():
        print(f'{name}: {result["decision"]}, couverture {result["mondes_seuil_maintenu_hors_echantillon"]}/{result["mondes"]}',
              flush=True)
    print(f"Résultats : {args.out}", flush=True)


if __name__ == "__main__":
    main()
