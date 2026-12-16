"""Paired summaries with independent graph as the resampling unit."""

from collections import defaultdict

import numpy as np

from skeleton import PRIMARY


STRATUM = ("family", "d", "n", "representation")
MEASURES = ("f1", "precision", "recall", "jaccard", "changed", "shd", "fp", "fn",
            "true_lost", "true_added", "false_removed", "false_added", "both_empty",
            "flips", "seconds", "r2")
PAIR_MEASURES = ("jaccard", "f1", "recall", "precision", "fp", "fn")


def intervals(groups):
    rng = np.random.default_rng(20261211)
    rows = []
    for key, worlds in sorted(groups.items()):
        means = np.array([np.mean(values) for _, values in sorted(worlds.items())])
        estimate = float(means.mean())
        low, high = "", ""
        if len(means) >= 2:
            resampled = rng.choice(means, size=(2000, len(means))).mean(1)
            low, high = np.quantile(resampled, [.025, .975])
        rows.append((key, dict(worlds=len(means), matched_rows=sum(map(len, worlds.values())),
                               mean=estimate, ci_low=low, ci_high=high)))
    return rows


def aggregate(rows):
    descriptive = defaultdict(lambda: defaultdict(list))
    contrasts = defaultdict(lambda: defaultdict(list))
    lookup = {}
    for row in rows:
        stratum = tuple(row[name] for name in STRATUM)
        observation = (*stratum, row["world"], row["draw"], row["replicate"])
        lookup[(*observation, row["method"], row["transform"])] = row
        treatment = row["method"], row["transform"]
        for metric in MEASURES:
            if metric in row:
                descriptive[(*stratum, *treatment, metric)][row["world"]].append(row[metric])

    for key, row in lookup.items():
        *observation, method, transform = key
        family, d, n, representation, world, draw, _ = observation
        stratum = family, d, n, representation
        comparisons = []
        if method != "fisher" and transform in ("native", PRIMARY):
            comparisons.append((f"{method}_minus_fisher_{transform}", (*observation, "fisher", transform)))
        if transform == PRIMARY:
            comparisons.append((f"{method}_{PRIMARY}_minus_native", (*observation, method, "native")))
        if transform == "native" and representation != "X_only":
            comparisons.append((f"{method}_native_minus_X_only",
                                (family, d, n, "X_only", world, draw, 0, method, "native")))
        for label, other_key in comparisons:
            other = lookup.get(other_key)
            if other is None:
                continue
            for metric in PAIR_MEASURES:
                if metric == "jaccard" and transform != PRIMARY:
                    continue
                contrasts[(*stratum, label, metric)][world].append(row[metric] - other[metric])
    return (
        [dict(zip((*STRATUM, "method", "transform", "metric"), keys), **stats)
         for keys, stats in intervals(descriptive)],
        [dict(zip((*STRATUM, "contrast", "metric"), keys), **stats)
         for keys, stats in intervals(contrasts)],
    )
