"""Ruche array entry point. Only stage execution imports scientific dependencies."""

import argparse
import csv
import errno
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


STAGES = ("pilot", "sweep", "learned")
HERE = Path(__file__).resolve().parent


def tasks(stage):
    if stage == "pilot":
        return [dict(seed=seed, family="chain3") for seed in range(3)]
    if stage == "sweep":
        return [dict(seed=seed, family=family) for seed in range(100, 132)
                for family in ("chain3", "collider3", "branch8")]
    return [dict(seed=seed, auxiliary=auxiliary) for seed in range(4)
            for auxiliary in ("env", "env_coarse", "batch", "none")]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def code_digest():
    h = hashlib.sha256()
    for path in sorted(HERE.rglob("*.py")):
        h.update(path.relative_to(HERE).as_posix().encode())
        h.update(digest(path).encode())
    return h.hexdigest()


def installed_versions():
    versions = {}
    for package in ("numpy", "scipy", "causal-learn", "pandas", "torch", "pyyaml"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    return versions


@contextmanager
def task_lock(path):
    # Linux releases the advisory lock if a Slurm job is interrupted. Atomic rename
    # below also protects concurrent invocations on platforms without flock.
    with path.open("a+b") as f:
        if os.name == "posix":
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        yield


def check_completed(folder, job, fingerprint):
    manifest = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
    if manifest["job"] != job or manifest["code_sha256"] != fingerprint:
        raise RuntimeError(f"Plan ou code différent pour {folder}. Utiliser un nouveau --out.")
    for name, sha in manifest["artifacts_sha256"].items():
        if digest(folder / name) != sha:
            raise RuntimeError(f"Fichier incomplet ou modifié : {folder / name}. "
                               "Préserver le dossier puis relancer dans un nouveau --out.")


def execute(stage, index, job, root):
    stage_dir = root / stage
    lock_dir = stage_dir / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    name = f"task_{index:03d}"
    final = stage_dir / name
    fingerprint = code_digest()
    identity = {"stage": stage, "index": index, **job}
    with task_lock(lock_dir / name):
        if final.exists():
            check_completed(final, identity, fingerprint)
            print(f"Déjà complet et vérifié : {final}")
            return
        work = Path(tempfile.mkdtemp(prefix=f".{name}_", dir=stage_dir))
        try:
            from records import Records
            with Records(work) as records:
                if stage == "learned":
                    from learned import run_learned
                    run_learned(records, **job)
                else:
                    from controlled import run_controlled
                    run_controlled(records, pilot=stage == "pilot", **job)
            if not records.graph_count:
                raise RuntimeError("Aucun graphe produit.")
            files = {p.name: digest(p) for p in sorted(work.iterdir()) if p.is_file()}
            manifest = dict(schema=1, job=identity, code_sha256=fingerprint,
                            python=platform.python_version(), packages=installed_versions(),
                            graph_count=records.graph_count, representation_count=records.repr_count,
                            degenerate_representation_count=records.failed_count,
                            distinct_ci_queries=records.ci_count, artifacts_sha256=files)
            (work / "complete.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                                encoding="utf-8")
            try:
                work.rename(final)
            except OSError as e:
                if e.errno not in (errno.EEXIST, errno.ENOTEMPTY, errno.EACCES) or not final.exists():
                    raise
                check_completed(final, identity, fingerprint)
            print(f"{records.graph_count} graphes : {final}")
        finally:
            if work.is_dir():
                shutil.rmtree(work)


def main():
    parser = argparse.ArgumentParser(description="PC et propagation des erreurs latentes")
    parser.add_argument("action", choices=("count", "plan", "run", "status"))
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--task", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    jobs = tasks(args.stage)
    if args.action == "count":
        print(len(jobs))
    elif args.action == "plan":
        writer = csv.DictWriter(sys.stdout, fieldnames=["task", *jobs[0].keys()], delimiter="\t",
                                lineterminator="\n")
        writer.writeheader()
        for i, job in enumerate(jobs):
            writer.writerow({"task": i, **job})
    else:
        if args.out is None:
            parser.error("--out est requis")
        if args.action == "status":
            completed = [i for i in range(len(jobs))
                         if (args.out / args.stage / f"task_{i:03d}" / "complete.json").is_file()]
            print(f"{len(completed)}/{len(jobs)} tâches publiées")
            print("indices manquants :", ",".join(str(i) for i in range(len(jobs)) if i not in completed))
            return
        if args.task is None or not 0 <= args.task < len(jobs):
            parser.error(f"--task doit être compris entre 0 et {len(jobs)-1}")
        execute(args.stage, args.task, jobs[args.task], args.out)


if __name__ == "__main__":
    main()
