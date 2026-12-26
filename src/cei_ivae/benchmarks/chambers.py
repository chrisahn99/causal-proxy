"""E19. Mask a randomized light source in the standard Light Tunnel.
Gamella, Peters & Buehlmann (2025), doi:10.1038/s42256-024-00964-x. Data CC BY 4.0.
"""
from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .build import write_dataset
from .loaders import BenchmarkGraph
from .sources import _download

ARCHIVE = 'lt_interventions_standard_v1.zip'
ADJ = 'adjacency_lt_standard.csv'
DATA_URL = 'https://causalchamber.s3.eu-central-1.amazonaws.com/downloadables/' + ARCHIVE
GRAPH_URL = ('https://raw.githubusercontent.com/juangamella/causal-chamber-package/'
             '087725404b9bad99df3160a2b3bd7da250f44fe3/causalchamber/ground_truth/adjacencies/' + ADJ)
ZIP_HASH = '8781960b5fff5d752f57566393d4b0f8706cac9b2cd2a3d3226442f17c7bab60'
GRAPH_HASH = '22e6e699f396e7967c198350a963639be01bee3c1d0a5ceaf2db4ffa8443670c'
SEED, SIZE = 1901, 1000
TARGET = 'red'
CHILDREN = {'current', 'ir_1', 'vis_1', 'ir_2', 'vis_2', 'ir_3', 'vis_3'}
RAW = Path('data/raw/E19')
DEST = Path('data/processed/benchmarks/E19/mask1')


def sources(raw=RAW, download=True):
    """Reuse verified local files, downloading missing ones only."""
    raw = Path(raw)
    for name, url in [(ARCHIVE, DATA_URL), (ADJ, GRAPH_URL)]:
        if download and not (raw / name).is_file():
            _download(url, raw / name, False)
    archive = (raw / ARCHIVE).read_bytes()
    graph = (raw / ADJ).read_text(encoding='utf-8-sig').strip()
    if hashlib.sha256(archive).hexdigest() != ZIP_HASH:
        raise ValueError('Unexpected light tunnel archive')
    if hashlib.sha256(graph.encode()).hexdigest() != GRAPH_HASH:
        raise ValueError('Unexpected adjacency matrix')
    adj = pd.read_csv(io.StringIO(graph), index_col=0)
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        with z.open('lt_interventions_standard_v1/uniform_reference.csv') as f:
            frame = pd.read_csv(f)
    return frame, adj


def make_graph(frame, adj):
    """Use only the 20 varying graph nodes. Exclude metadata and fixed controls."""
    if adj.shape != (38, 38) or not adj.index.equals(adj.columns) or not adj.index.is_unique:
        raise ValueError('Invalid reference dimensions or node order')
    if not adj.isin([0, 1]).all().all() or int(adj.values.sum()) != 57:
        raise ValueError('Unexpected physical graph')
    if len(frame) != 10000 or not frame.columns.is_unique or not set(adj.columns) <= set(frame):
        raise ValueError('Expected the complete uniform_reference experiment')
    nodes = frame.loc[:, adj.columns]
    if not np.isfinite(nodes.to_numpy(dtype=float)).all():
        raise ValueError('Non-finite measurement')
    names = nodes.columns[nodes.nunique() > 1].tolist()
    a = adj.loc[names, names]
    if len(names) != 20 or TARGET not in names or int(a.values.sum()) != 39:
        raise ValueError('Unexpected varying subgraph')
    if a[TARGET].any() or set(a.columns[a.loc[TARGET] == 1]) != CHILDREN:
        raise ValueError('Check edge orientation and the masked root')
    idx = np.sort(np.random.default_rng(SEED).choice(len(frame), SIZE, replace=False))
    x = nodes[names].iloc[idx].to_numpy(dtype=float)
    if np.any(np.ptp(x, axis=0) == 0):
        raise ValueError('A selected feature is constant')
    graph = BenchmarkGraph('E19', 1, names, x, a.to_numpy(dtype=np.int8), 'physical_model',
                           info=dict(experiment='uniform_reference', sample_seed=SEED,
                                     source_rows=len(frame), chamber='lt_standard'))
    graph.validate()
    return graph, idx


def prepare(raw=RAW, dest=DEST, download=True):
    graph, idx = make_graph(*sources(raw, download))
    dest = Path(dest)
    csv = write_dataset(graph, dest, hidden=[graph.names.index(TARGET)],
                        source_info=dict(data=DATA_URL, graph=GRAPH_URL, sha256=ZIP_HASH,
                                         graph_sha256_normalized=GRAPH_HASH))
    meta = dest / 'meta'
    meta.mkdir(exist_ok=True)
    np.savetxt(meta / 'source_rows_zero_based.txt', idx, fmt='%d')
    return csv.with_suffix('.yaml')
