"""Prepare, run, resume or inspect E19 from an independent checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

CFG = Path("configs/backlog/E19_chamber.yaml")
OUT = Path("results/backlog/E19")
REPORT = Path("docs/backlog/E19")
CASES = {("none", "insample"), ("oracle", "insample"), ("pca", "insample"),
         ("pca", "lpo_exact"), ("vae", "insample"), ("vae", "lpo_blocks")}
TESTS = ("fisherz", "gcm")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_data(sidecar):
    import numpy as np
    from cei_ivae.proxy.transfer import load_masked
    from cei_ivae.proxy.scoring import pair_classes
    ds = load_masked(sidecar)
    require(ds.X.shape == (1000, 19) and ds.H.shape == (1000, 1)
            and "red" not in ds.names and np.isfinite(ds.X).all(), "Invalid mask")
    counts = {k: int(v.sum()) for k, v in pair_classes(ds.truth).items()}
    require(counts == {"T": 32, "C": 21, "O": 118}, f"Invalid pair classes {counts}")
    return counts


def plan(offline):
    from cei_ivae.benchmarks.chambers import prepare, ZIP_HASH, GRAPH_HASH, SEED
    from cei_ivae.proxy.sweep import expand_jobs, load_config
    path = prepare(download=not offline)
    counts = verify_data(path)
    config = load_config(CFG)
    jobs = expand_jobs(config)
    ids = {j["job_id"] for j in jobs}
    require(len(jobs) == len(ids) == 6 and all(Path(j["benchmark_path"]) == path for j in jobs),
            "Expected six unique jobs for the single E19 mask")
    require({(j["proxy"]["kind"],j["proxy"]["encoder"]) for j in jobs} == CASES, "Wrong encoders")
    print("E19 | 1000 rows | red hidden | 19 observed |", counts, "| 6 jobs | 13 scores", flush=True)
    files = [CFG, Path("scripts/e19.py"), path, path.with_suffix(".csv"),
             path.parent/"meta/source_rows_zero_based.txt", *sorted(Path("src/cei_ivae").rglob("*.py"))]
    fingerprint = hashlib.sha256()
    for f in files:
        fingerprint.update(f.as_posix().encode())
        fingerprint.update(hashlib.sha256(f.read_bytes()).digest())
    return ids, dict(protocol_sha256=fingerprint.hexdigest(), archive_sha256=ZIP_HASH,
                     graph_sha256_normalized=GRAPH_HASH, row_seed=SEED, jobs=sorted(ids))


def progress(folder=OUT):
    parts = {p.stem for p in (folder/"parts").glob("*.csv") if p.stat().st_size}
    errors = {p.stem for p in (folder/"errors").glob("*.txt")} - parts
    print(f"E19 | {len(parts)}/6 jobs | {len(errors)} unresolved errors", flush=True)
    for job in sorted(errors):
        print(folder/"errors"/(job+".txt"))
    return parts, errors


def summarize(df, ids, n=1000):
    import numpy as np
    import pandas as pd
    keys = ["kind","encoder","learner","ci_test"]
    expected = {(k,e,"pc_always",t) for k,e in CASES for t in TESTS}
    expected.add(("none","insample","lrps_ges","bic"))
    require(len(df) == 13 and set(df.job_id) == ids and len(ids) == 6
            and set(df[keys].itertuples(index=False,name=None)) == expected, "Missing or duplicate method")
    require(df.timeout.eq(False).all() and df.n_test_rows.eq(n).all() and df.correction.eq("none").all()
            and df.world_id.eq("E19/g1").all() and df.q.eq(1).all(), "Timeout or mixed protocols")
    for group, size in [("T",32), ("C",21), ("O",118)]:
        require(df["n_pairs_"+group].eq(size).all(), "Wrong pair counts")
    metrics = ["skel_f1","T_recall","C_linked_share","O_linked_share"]
    require(np.isfinite(df[metrics]).all().all(), "Invalid scores")
    require((df.skel_fp == df.C_linked + df.O_linked).all() and (df.skel_tp + df.skel_fn == 32).all(),
            "Inconsistent edge counts")
    table = df[keys+metrics+["skel_tp","skel_fp","skel_fn","C_linked","O_linked",
                            "span_r2_pair","leak_edges","leak_nonadj"]].sort_values(keys)
    rows = []
    for test in TESTS:
        ref = table[table.ci_test == test].set_index(["kind","encoder"])
        for kind, variant in [("pca","lpo_exact"),("vae","lpo_blocks")]:
            for left,right in [((kind,variant),(kind,"insample")),
                               ((kind,variant),("none","insample")),
                               ((kind,"insample"),("none","insample"))]:
                diff = ref.loc[left,metrics] - ref.loc[right,metrics]
                rows.append(dict(ci_test=test, left="/".join(left), right="/".join(right),
                                 **{"delta_"+m:float(diff[m]) for m in metrics}))
    return table, pd.DataFrame(rows)


def main():
    os.chdir(ROOT)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["preparer","lancer","etat","rapport"])
    ap.add_argument("--workers", type=int, default=4, choices=range(1,7))
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    if a.action == "etat":
        progress()
        return
    ids, protocol = plan(a.offline)
    if a.action == "preparer":
        return
    stamp = OUT/"manifest.json"
    if stamp.exists():
        original = json.loads(stamp.read_text())
        require(original["protocol"] == protocol, "Protocol changed. Do not mix existing results.")
    else:
        require(a.action == "lancer" and not OUT.exists(), "No validated run manifest")
        OUT.mkdir(parents=True)
        rev = subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True).stdout.strip()
        stamp.write_text(json.dumps(dict(git_head=rev, protocol=protocol),indent=2))
    if a.action == "lancer":
        from cei_ivae.proxy.sweep import run_sweep
        run_sweep(CFG,OUT,workers=a.workers)
    parts, errors = progress()
    require(parts == ids and not errors, "Incomplete sweep. Check errors and resume with lancer.")
    from cei_ivae.proxy.sweep import collect
    scores, contrasts = summarize(collect(OUT),ids)
    REPORT.mkdir(exist_ok=True,parents=True)
    scores.to_csv(REPORT/"scores.csv",index=False)
    contrasts.to_csv(REPORT/"contrasts.csv",index=False)
    (REPORT/"manifest.json").write_bytes(stamp.read_bytes())
    print(contrasts.round(4).to_string(index=False))
    print("Validated 6 jobs and 13 scores.", REPORT.resolve())


if __name__ == "__main__":
    main()
