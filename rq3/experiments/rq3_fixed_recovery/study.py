"""Source contracts shared by training, replay, and evaluation."""
import csv
import hashlib
import io
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
HISTORY = HERE.parents[1] / "resultats_rq3_2026-12-14"
KIT = HISTORY / "RQ3_Ruche_2026-12-11"
SHA = "63513aa883744086d2a9b1d796a4f8c25eb45a855091793d04476d752b4ca3ec"
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(HISTORY))
import design  # noqa: E402


def fresh_plan():
    cases = [dict(family=f, d=d, world=w, draw=0)
             for f in ("hub", "modular") for d in (10, 30) for w in range(3100, 3112)]
    return [dict(c, task=t) for t, c in enumerate(cases)]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for buf in iter(lambda: handle.read(2**20), b""):
            h.update(buf)
    return h.hexdigest()


def historical(path, tasks):
    """Use only the 240 main tasks, never extract paths from the tar."""
    if digest(path) != SHA:
        raise ValueError("Unexpected latent archive digest")
    with tarfile.open(path, "r:") as tf:
        members = [r for r in tf if r.isfile() and "/main/latents/" in r.name
                   and r.name.endswith(".npz")]
        files = {int(Path(m.name).stem): m for m in members}
        if len(members) != 240 or sorted(files) != list(range(240)):
            raise ValueError("Duplicate or missing main task")
        for t in tasks:
            yield io.BytesIO(tf.extractfile(files[t]).read())


def save_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))
