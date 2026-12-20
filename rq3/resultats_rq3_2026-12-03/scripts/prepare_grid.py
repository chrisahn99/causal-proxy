"""Restore the 20 baseline tables expected by the December 3 analyses."""
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main():
    for dim, first in [(10, 0), (30, 10)]:
        source = ROOT / "grille_initiale" / f"{dim}_variables" / f"RQ3_resultats_{dim}_variables.zip"
        with ZipFile(source) as archive:
            for task in range(first, first + 10):
                rel = f"linear/task_{task:02d}/models.csv"
                data = archive.read(rel)
                path = ROOT / "results" / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    if path.read_bytes() != data:
                        raise FileExistsError(f"Different table already present at {path}")
                else:
                    with path.open("xb") as stream:
                        stream.write(data)
    print("Verified 20 baseline tables under results/linear.")


if __name__ == "__main__":
    main()
