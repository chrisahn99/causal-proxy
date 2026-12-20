"""Check the RQ3 checkout on CPU without training or downloading data."""
import csv
import hashlib
import io
import math
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
EARLY = ROOT / "resultats_rq3_2026-12-03"
HISTORY = ROOT / "resultats_rq3_2026-12-14"
EXPERIMENTS = ROOT / "experiments"


def check_grid():
    total = 0
    for d, first in [(10, 0), (30, 10)]:
        path = EARLY / "grille_initiale" / f"{d}_variables" / f"RQ3_resultats_{d}_variables.zip"
        with ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"Corrupt archive: {path}")
            for idx in range(first, first + 10):
                data = archive.read(f"linear/task_{idx:02d}/models.csv").decode("utf-8-sig")
                models = list(csv.DictReader(io.StringIO(data)))
                if len(models) != 206 or len({m["model_id"] for m in models}) != 206:
                    raise ValueError(f"Wrong model count for task {idx}")
                total += len(models)
    print(f"Initial grid: {total} models and controls in 20 worlds", flush=True)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_mirror():
    # Keep only the RQ3 checks from the historical multi-question audit.
    mirror = EXPERIMENTS / "rq3_mirror"
    rows = read(mirror / "rq3/rows.csv")
    pairs = read(mirror / "native/rows.csv")
    if len(rows) != 3360 or len(pairs) != 10080:
        raise ValueError("Missing or unexpected representations or pairs")
    for row in rows:
        errors = [abs(float(row[k])) for k in ("err_r2", "err_leak", "err_gram", "err_identity")]
        if row["rotation"] != "0" or not all(v < 1e-9 for v in errors):
            raise ValueError(f"Control failed in task {row['task']}")
    for row in pairs:
        expected = abs(float(row["f1_a"]) - float(row["f1_b"]))
        if not math.isclose(expected, float(row["abs_f1"]), abs_tol=1e-12):
            raise ValueError(f"Inconsistent F1 difference in task {row['task']}")
    tested = set()
    for ref in read(HISTORY / "contrastes/core_paired_contrasts.csv"):
        if (ref["representation"] not in {"PCA", "VAE", "iVAE"} or ref["metric"] != "f1"
                or ref["contrast"] != "fisher_native_minus_X_only"):
            continue
        key = (ref["representation"], ref["n"], ref["d"], ref["family"])
        delta = [float(r["f1_native"]) - float(r["f1_x"]) for r in rows
                 if (r["model"], r["n"], r["d"], r["family"]) == key]
        if len(delta) != int(ref["matched_rows"]) or not delta or key in tested:
            raise ValueError(f"Historical count mismatch: {key}")
        if not abs(sum(delta) / len(delta) - float(ref["mean"])) < 1e-12:
            raise ValueError(f"Historical contrast mismatch: {key}")
        tested.add(key)
    if len(tested) != 24:
        raise ValueError("Expected 24 matched F1 contrasts")
    print(f"Mirror: {len(rows)} rows, {len(pairs)} native pairs, {len(tested)} matched contrasts",
          flush=True)


def main():
    check_grid()
    check_mirror()
    geometry = EXPERIMENTS / "rq3_geometry"
    for line in (geometry / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(None, 1)
        if hashlib.sha256((geometry / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Geometry file changed: {name}")
    # Separate interpreters keep the historical modules named pc.py independent.
    for folder, args in [(HISTORY, ["residu/analyse_rejeu.py"]),
                         (geometry, ["verify.py"]),
                         (EXPERIMENTS / "rq3_fixed_recovery", ["-m", "unittest"])]:
        subprocess.run([sys.executable, "-B", *args], cwd=folder, check=True)
    print("RQ3 checkout verified.")


if __name__ == "__main__":
    main()
