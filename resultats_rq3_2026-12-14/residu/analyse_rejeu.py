"""Summarize matched Fisher-Z queries from the residual pilot."""

import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

METRICS = ("margin_aligned", "abs_delta_r", "projector_gap")


def summaries(rows):
    groups = {False: [], True: []}
    for row in rows:
        groups[row["flip_T_B"] == "1"].append(row)
    return {
        flipped: (
            len(group),
            {metric: median(float(row[metric]) for row in group) for metric in METRICS}
            if group else {},
        )
        for flipped, group in groups.items()
    }


def main():
    pilot = Path(__file__).with_name("pilote")
    traces = sorted(pilot.glob("monde_*/rejeu.csv.gz"))
    if not traces:
        raise SystemExit(f"Aucune trace trouvée dans {pilot}")

    by_world = defaultdict(list)
    for trace in traces:
        with gzip.open(trace, "rt", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["visited_T"] == row["visited_B"] == "1":
                    key = (row["family"], row["d"], row["world"])
                    by_world[key].append(row)

    combined = summaries(row for rows in by_world.values() for row in rows)
    stable_count, stable = combined[False]
    flipped_count, flipped = combined[True]
    print(f"{len(by_world)} mondes, {stable_count + flipped_count} tests communs")
    print(f"{flipped_count} basculements, {stable_count} décisions identiques")
    print("Indicateur : médiane des basculements / médiane des décisions identiques")
    for metric in METRICS:
        print(f"{metric}: {flipped[metric]:.6f} / {stable[metric]:.6f}")

    directions = {metric: Counter() for metric in METRICS}
    for rows in by_world.values():
        scores = summaries(rows)
        if not scores[False][0] or not scores[True][0]:
            continue
        for metric in METRICS:
            delta = scores[True][1][metric] - scores[False][1][metric]
            directions[metric]["baisse" if delta < 0 else "hausse" if delta > 0 else "égalité"] += 1
    print("Sens par monde pour les tests qui basculent")
    for metric, counts in directions.items():
        print(f"{metric}: {dict(counts)}")


if __name__ == "__main__":
    main()
