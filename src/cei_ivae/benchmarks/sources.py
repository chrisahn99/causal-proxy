"""
Registry of the external benchmark datasets (Marcos's batch) and their download.

Each source is one archive with one or several (data, reference graph) pairs. Archives are
downloaded once into ``<raw_root>/<ID>/`` (git-ignored) and reused afterwards.
"""

from __future__ import annotations

import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict

from ..failure_modes.datasets import file_sha256


@dataclass(frozen=True)
class Source:
    """One benchmark archive.

    ``reference_type``: ``exact_dag`` (generating DAG of a simulator), ``physical_model``,
    ``partial`` or ``cyclic``. Results of different reference types are never pooled.
    """

    bench_id: str
    name: str
    family: str             # loader: "grandag" | "csuite" | "beeline" | "causal_chambers"
    url: str
    filename: str
    reference_type: str
    domain: str
    article: str
    license: str = ""
    notes: str = ""
    extra_files: tuple = ()  # ((url, filename), ...) downloaded next to the main file

    def to_dict(self) -> dict:
        return asdict(self)


SOURCES: Dict[str, Source] = {
    "B01": Source(
        bench_id="B01", name="syntren", family="grandag",
        url="https://raw.githubusercontent.com/kurowasan/GraN-DAG/master/data/syntren_p20.zip",
        filename="syntren_p20.zip", reference_type="exact_dag", domain="biology (gene-network simulator)",
        article="https://pmc.ncbi.nlm.nih.gov/articles/PMC1373604/",
        notes="10 networks of 20 genes, 500 samples each, from one simulator (SynTReN): not 10 independent "
              "studies. Simulator truth, not validated biology.",
    ),
    "G01": Source(
        bench_id="G01", name="grandag_er_gp", family="grandag",
        url="https://raw.githubusercontent.com/kurowasan/GraN-DAG/master/data/data_p10_e10_n1000_GP.zip",
        filename="data_p10_e10_n1000_GP.zip", reference_type="exact_dag", domain="generic synthetic",
        article="https://arxiv.org/abs/1906.02226",
        notes="50 Erdos-Renyi DAGs, 10 nodes, ~10 edges, 1000 samples, Gaussian-process mechanisms "
              "(non-linear: Fisher-z may miss dependencies).",
    ),
    "G04": Source(
        bench_id="G04", name="csuite_large_backdoor", family="csuite",
        url="https://github.com/microsoft/csuite/releases/download/v0.1/csuite_large_backdoor.zip",
        filename="csuite_large_backdoor.zip", reference_type="exact_dag", domain="generic synthetic",
        article="https://arxiv.org/abs/2202.02195", license="MIT",
        notes="9 nodes, backdoor structure. Only train.csv is used for discovery; interventions.json "
              "(interventional environments) is a separate protocol and is ignored.",
    ),
    "P03": Source(
        bench_id="P03", name="causal_chambers_wind_tunnel", family="causal_chambers",
        url="https://causalchamber.s3.eu-central-1.amazonaws.com/downloadables/wt_bernoulli_v1.zip",
        filename="wt_bernoulli_v1.zip", reference_type="physical_model", domain="physics (real measurements)",
        article="https://arxiv.org/abs/2404.11341", license="data CC BY 4.0, code MIT",
        notes="Wind tunnel time series (~6.6 Hz). The fan loads are redrawn every ~100 rows; one sample per load "
              "regime (mean of its last rows, after settling). Only variables that vary are kept; the others are "
              "constant settings, so restricting the graph to the varying ones is exact.",
        extra_files=(("https://raw.githubusercontent.com/juangamella/causal-chamber-package/main/causalchamber/"
                      "ground_truth/adjacencies/adjacency_wt_standard.csv", "adjacency_wt_standard.csv"),),
    ),
    "B09": Source(
        bench_id="B09", name="beeline_gsd", family="beeline",
        url="https://raw.githubusercontent.com/Murali-group/Beeline/master/inputs/example/GSD/ex1/ExpressionData.csv",
        filename="ExpressionData.csv", reference_type="cyclic", domain="biology (BoolODE simulation)",
        article="https://pmc.ncbi.nlm.nih.gov/articles/PMC7098173/", license="GPL-3.0",
        notes="Gonadal sex determination network: cycles and self-loops (outside the DAG hypothesis). Score the "
              "skeleton only, in its own category. Self-loops are removed from the adjacency. Cells come from two "
              "trajectories (PseudoTime1 / PseudoTime2); the trajectory label is kept as a non-node column.",
        extra_files=(("https://raw.githubusercontent.com/Murali-group/Beeline/master/inputs/example/GSD/ex1/"
                      "PseudoTime.csv", "PseudoTime.csv"),
                     ("https://raw.githubusercontent.com/Murali-group/Beeline/master/inputs/example/GSD/"
                      "GroundTruthNetwork.csv", "GroundTruthNetwork.csv")),
    ),
}


def raw_path(bench_id: str, raw_root: str | Path) -> Path:
    src = SOURCES[bench_id]
    return Path(raw_root) / bench_id / src.filename


def fetch(bench_id: str, raw_root: str | Path = "data/raw/benchmarks", force: bool = False) -> Path:
    """Download the archive of ``bench_id`` unless it is already there. Returns its path."""
    if bench_id not in SOURCES:
        raise KeyError(f"unknown benchmark {bench_id!r}; known: {sorted(SOURCES)}")
    src = SOURCES[bench_id]
    path = raw_path(bench_id, raw_root)
    for url, name in ((src.url, src.filename), *src.extra_files):
        _download(url, path.parent / name, force)
    return path


def _download(url: str, path: Path, force: bool) -> None:
    if path.exists() and not force:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(path)                   # atomic: the file is either complete or absent


def archive_info(bench_id: str, raw_root: str | Path = "data/raw/benchmarks") -> dict:
    """Source metadata plus the sha256 of the local archive (stored with every converted dataset)."""
    path = raw_path(bench_id, raw_root)
    return dict(SOURCES[bench_id].to_dict(), archive=str(path), sha256=file_sha256(path))
