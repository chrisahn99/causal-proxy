"""Download and convert external benchmark datasets for the graph corpus.

B02: Sachs protein signalling (GraN-DAG continuous version)
G02: GraN-DAG scale-free graphs with GP mechanisms (first graphs only)
P01: causalAssembly, Station 1 (Bosch)

Output per dataset: data/external/<id>/data.csv and truth_adjacency.csv
Adjacency convention (same as the repo): A[i, j] = 1 means i -> j.
"""
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path("data/external")
SACHS_URL = "https://raw.githubusercontent.com/kurowasan/GraN-DAG/master/data/sachs.zip"
G02_URL = "https://raw.githubusercontent.com/kurowasan/GraN-DAG/master/data/data_sf_p10_e10_n1000_GP.zip"
P01_DATA_URL = ("https://raw.githubusercontent.com/boschresearch/causalAssembly/main/"
                "data/data_sets/n_500_synthdata/assembly_Station1.csv")
P01_TRUTH_URL = ("https://raw.githubusercontent.com/boschresearch/causalAssembly/main/"
                 "data/ground_truth/ground_truth.json")
G02_GRAPHS = [1, 2, 3, 4, 5]


def fetch(url):
    with urllib.request.urlopen(url) as response:
        return response.read()


def save(dataset_id, data, adjacency):
    folder = OUT_DIR / dataset_id
    folder.mkdir(parents=True, exist_ok=True)
    data.to_csv(folder / "data.csv", index=False)
    adjacency.to_csv(folder / "truth_adjacency.csv")
    print(f"{dataset_id}: X {data.shape}, true edges {int(adjacency.values.sum())}")


def find_member(archive, filename, must_contain=""):
    matches = [name for name in archive.namelist()
               if Path(name).name == filename and must_contain in name]
    if len(matches) != 1:
        raise FileNotFoundError(f"{filename} ({must_contain}): found {matches}")
    return matches[0]


def load_npy(archive, member):
    return np.load(io.BytesIO(archive.read(member)), allow_pickle=True)


def grandag_dataset(archive, idx, must_contain="", names=None):
    X = load_npy(archive, find_member(archive, f"data{idx}.npy", must_contain))
    dag = load_npy(archive, find_member(archive, f"DAG{idx}.npy", must_contain))
    if names is None or len(names) != X.shape[1]:
        names = [f"x{i}" for i in range(X.shape[1])]
    data = pd.DataFrame(X, columns=names)
    adjacency = pd.DataFrame((dag != 0).astype(int), index=names, columns=names)
    return data, adjacency


def prepare_sachs():
    archive = zipfile.ZipFile(io.BytesIO(fetch(SACHS_URL)))
    names = None
    headers = [n for n in archive.namelist() if Path(n).name == "sachs-header.npy"]
    if headers:
        names = [str(h) for h in load_npy(archive, headers[0])]
    data, adjacency = grandag_dataset(archive, 1, must_contain="continuous", names=names)
    save("B02_sachs", data, adjacency)


def prepare_g02():
    archive = zipfile.ZipFile(io.BytesIO(fetch(G02_URL)))
    for idx in G02_GRAPHS:
        data, adjacency = grandag_dataset(archive, idx)
        save(f"G02_sf_gp_{idx:02d}", data, adjacency)


def prepare_p01():
    data = pd.read_csv(io.BytesIO(fetch(P01_DATA_URL)))
    truth = json.loads(fetch(P01_TRUTH_URL))
    # NetworkX adjacency format: nodes[i] has an outgoing edge to each entry of adjacency[i]
    nodes = [node["id"] for node in truth["nodes"]]
    edges = [(nodes[i], nbr["id"]) for i, nbrs in enumerate(truth["adjacency"]) for nbr in nbrs]
    cols = list(data.columns)
    missing = [c for c in cols if c not in nodes]
    if missing:
        raise KeyError(f"Columns absent from ground truth: {missing}")
    adjacency = pd.DataFrame(0, index=cols, columns=cols)
    external_parents = set()
    for parent, child in edges:
        if child in cols and parent in cols:
            adjacency.loc[parent, child] = 1
        elif child in cols:
            external_parents.add(parent)
    save("P01_station1", data, adjacency)
    # Parents outside Station 1 are unobserved here: they can act as hidden confounders
    print(f"P01: {len(external_parents)} parent(s) outside Station 1: {sorted(external_parents)}")


if __name__ == "__main__":
    prepare_sachs()
    prepare_g02()
    prepare_p01()