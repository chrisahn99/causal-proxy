"""Audit the historical half-dose at fixed CI queries, then rerun the search."""
import argparse
import csv
import gzip
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from pc import basis, center, correlations, cutoff, distance, gram, score, skeleton
from study import HISTORY, design, historical, read_csv, save_csv
import rq3_pilote_alignement as align

PILOT = HISTORY / "residu" / "pilote"
N = 300


def key(row):
    return int(row["a"]), int(row["b"])


def same_case(row, c):
    return (row["family"], int(row["d"]), int(row["world"])) == (c["family"], c["d"], c["world"])


def fixed_trace(case, index):
    traces = defaultdict(dict)
    path = PILOT / f"monde_{index:02d}" / "rejeu.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            if not same_case(r, case):
                raise ValueError(f"Case mismatch {path}")
            if r["visited_T"] == r["visited_B"] == "1":
                s = tuple(int(k) for k in r["S"].split(":") if k)
                q = (int(r["i"]), int(r["j"]), s)
                sub = traces[key(r)]
                if q in sub:
                    raise ValueError("Duplicate query")
                sub[q] = (float(r["r_aligned"]), float(r["r_b"]), int(r["flip_T_B"]))
    return traces


def middle_grams(x, a, b):
    u, v = basis(center(a)), basis(center(b))
    left, cos, right = np.linalg.svd(u.T @ v)
    if min(cos) < 1e-9:
        raise ValueError("Nonunique geodesic")
    mid = (u @ left + v @ right.T) / np.sqrt(2 * (1 + cos))
    return dict(linear=gram(x, (a + b) / 2), grassmann=gram(x, mid),
                average=(gram(x, a) + gram(x, b)) / 2)


def compare(case, pair, x, a, b, truth, old, historical_dose):
    ta, tb = {}, {}
    ea = skeleton(gram(x, a), N, trace=ta)
    eb = skeleton(gram(x, b), N, trace=tb)
    if ta.keys() & tb.keys() != old.keys():
        raise ValueError("Common historical queries not recovered")
    rho_error = max(max(abs(ta[q] - r), abs(tb[q] - s)) for q, (r, s, _) in old.items())
    if rho_error > 1e-8:
        raise ValueError(rho_error)
    moving = ea ^ eb
    qa = {q for q in old if abs(ta[q]) > cutoff(N, 3, len(q[2]))}
    qb = {q for q in old if abs(tb[q]) > cutoff(N, 3, len(q[2]))}
    changed = qa ^ qb
    if changed != {q for q, (_, _, flip) in old.items() if flip}:
        raise ValueError("Different endpoint decisions")
    paths = {}
    for name, g in middle_grams(x, a, b).items():
        rho = correlations(g)
        tests = {(i, j, s) for i, j, s in old if abs(rho(s)[i, j]) > cutoff(N, 3, len(s))}
        rho.cache_clear()
        paths[name] = skeleton(g, N), tests

    e0, q0 = paths["linear"]
    for name, (em, qm) in paths.items():
        transient = (ea ^ em) - moving
        fixes = transient & (ea ^ truth)
        reproduced = len((ea ^ em) & moving)
        row = dict(family=case["family"], d=case["d"], world=case["world"],
                   task=case["task"], a=pair[0], b=pair[1], path=name,
                   queries=len(old), query_changes=len(changed),
                   query_reproduced=len((qa ^ qm) & changed),
                   query_extra=len((qa ^ qm) - changed),
                   query_vs_linear=len(q0 ^ qm), max_r_error=rho_error,
                   target=len(moving), reproduced=reproduced,
                   fraction=reproduced / len(moving) if moving else "",
                   extra=len(transient), fixes=len(fixes), wrong=len(transient - fixes),
                   edges_vs_linear=len(em ^ e0), gain=distance(ea, eb) - distance(em, eb),
                   f1=score(em, truth)["f1"], f1_start=score(ea, truth)["f1"],
                   f1_end=score(eb, truth)["f1"])
        if name == "linear":
            for here, there in [("target", "n_target_flips"), ("reproduced", "n_reproduced"),
                                ("gain", "gain_jaccard"), ("f1", "f1")]:
                np.testing.assert_allclose(row[here], float(historical_dose[there]), atol=1e-10, rtol=0)
            if len(ea ^ em) != int(historical_dose["n_observed_flips"]):
                raise ValueError("Historical graph count differs")
        yield row


def replay(archive):
    cases = [c for c in design.tasks("main", "core")
             if c["world"] in (102, 103, 104) and c["draw"] == 0]
    paths = historical(archive, [c["task"] for c in cases])
    doses = [r for r in read_csv(PILOT / "doses.csv") if float(r["dose"]) == .5]
    rows = []
    for idx, (case, stream) in enumerate(zip(cases, paths)):
        old = fixed_trace(case, idx)
        with np.load(stream, allow_pickle=False) as raw:
            x, z, cal = [np.asarray(raw[k], dtype=float) for k in ("X", "iVAE", "iVAE_cal")]
            truth = set(zip(*np.nonzero(raw["B"])))
        actual = {key(r): r for r in doses if same_case(r, case) and r["condition"] == "reel"}
        qualified = set()
        for i, j in combinations(range(3), 2):
            scores = align.cross_validation(cal[i], cal[j])
            kind = max(scores, key=lambda variant: min(scores[variant]))
            if min(scores[kind]) < align.THRESHOLD:
                continue
            pair = i, j
            qualified.add(pair)
            if kind != actual[pair]["variant"]:
                raise ValueError("Historical alignment mismatch")
            start = align.predict(align.fit(cal[i], cal[j]), z[i, :N], kind)
            records = compare(case, pair, x[:N], start, z[j, :N], truth, old[pair], actual[pair])
            controls = [r for r in doses if same_case(r, case) and key(r) == pair
                        and r["condition"] == "permute"]
            if len(controls) != 9:
                raise ValueError("Missing pilot controls")
            for r in records:
                r["permuted_fraction"] = (np.mean([float(q["fraction_reproduced"]) for q in controls])
                                          if r["target"] else "")
                rows.append(r)
        if qualified != set(old) or qualified != set(actual):
            raise ValueError("Different set of qualified pairs")
    linear = [r for r in rows if r["path"] == "linear"]
    got = len(linear), sum(r["queries"] for r in linear), sum(r["query_changes"] for r in linear)
    if got != (32, 24563, 937):
        raise ValueError(f"Unexpected historical counts: {got}")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    save_csv(args.out / "replay.csv", replay(args.archive))
    print("Historical endpoints and dose 0.5 verified for 32 pairs.")
