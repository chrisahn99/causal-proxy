"""
From a raw table on disk to the ``(X, U)`` matrices consumed by the iVAE.

**Plug-and-play contract for any new dataset**: one table (CSV / TSV / parquet),
one row per sample, containing

* the abundance columns (taxa)       -> become ``X`` after pre-processing,
* the metadata columns (age, diet...) -> some of them become ``U``,
* optionally an id column.

Feature columns can be given explicitly, by prefix (``taxon_``), or by regex.
Alternatively, abundances and metadata can live in two files joined on an id
column (``metadata_path`` + ``id_column``). See ``docs/ADDING_A_DATASET.md``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from .auxiliary import encode_auxiliary
from .preprocessing import apply_steps


@dataclass
class DataConfig:
    """Where the data is and how to turn it into ``X`` and ``U``.

    Attributes
    ----------
    path : str
        Table with abundances (and possibly metadata).
    metadata_path : str, optional
        Separate metadata table, merged on ``id_column``.
    id_column : str, optional
        Sample identifier column.
    feature_columns : list of str, optional
        Explicit list of taxa columns.
    feature_prefix : str, optional
        Use every column starting with this prefix as a feature.
    feature_regex : str, optional
        Use every column matching this regex as a feature.
    aux : list
        Auxiliary variable specs (see :class:`cei_ivae.data.auxiliary.AuxSpec`).
    aux_combine : bool
        Cross categorical aux columns into a single segment variable.
    preprocessing : list of dict
        Steps for :func:`cei_ivae.data.preprocessing.apply_steps`.
    dropna : bool
        Drop rows with missing values in the used columns.
    ground_truth : str, optional
        ``*_ground_truth.npz`` file (synthetic data only) to evaluate results.
    """

    path: str = "data/toy/toy_microbiome.csv"
    metadata_path: Optional[str] = None
    id_column: Optional[str] = "sample_id"
    feature_columns: Optional[List[str]] = None
    feature_prefix: Optional[str] = None
    feature_regex: Optional[str] = None
    aux: List = field(default_factory=list)
    aux_combine: bool = False
    preprocessing: List[dict] = field(default_factory=lambda: [{"name": "standardize"}])
    dropna: bool = True
    ground_truth: Optional[str] = None


@dataclass
class PreparedData:
    """Model-ready data.

    Attributes
    ----------
    X : ndarray (n_samples, n_features), float32 -- pre-processed abundances
    U : ndarray (n_samples, aux_dim), float32    -- encoded auxiliary variables
    feature_names : list of str
    aux_names : list of str
    sample_ids : list
    frame : DataFrame -- the merged raw table (for plotting / colouring by metadata)
    """

    X: np.ndarray
    U: np.ndarray
    feature_names: List[str]
    aux_names: List[str]
    sample_ids: list
    frame: pd.DataFrame

    @property
    def n_samples(self) -> int:
        return self.X.shape[0]

    def summary(self) -> str:
        return (f"{self.n_samples} samples | {self.X.shape[1]} features | "
                f"aux_dim={self.U.shape[1]} ({', '.join(self.aux_names[:6])}{'...' if len(self.aux_names) > 6 else ''})")


def load_table(path: str | Path) -> pd.DataFrame:
    """Read a CSV / TSV / parquet file into a DataFrame (format from the extension)."""
    path = Path(path)
    if path.suffix in (".tsv", ".txt"):
        return pd.read_csv(path, sep="\t")
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def select_feature_columns(df: pd.DataFrame, cfg: DataConfig) -> List[str]:
    """Resolve the list of feature (taxa) columns from the config."""
    if cfg.feature_columns:
        missing = set(cfg.feature_columns) - set(df.columns)
        if missing:
            raise KeyError(f"Feature columns not found: {sorted(missing)[:5]}...")
        return list(cfg.feature_columns)
    if cfg.feature_prefix:
        cols = [c for c in df.columns if str(c).startswith(cfg.feature_prefix)]
    elif cfg.feature_regex:
        cols = [c for c in df.columns if re.search(cfg.feature_regex, str(c))]
    else:
        raise ValueError("Specify one of feature_columns / feature_prefix / feature_regex.")
    if not cols:
        raise ValueError("No feature column matched.")
    return cols


def prepare_data(cfg: DataConfig, df: Optional[pd.DataFrame] = None) -> PreparedData:
    """Load (or take) a table and build the model-ready :class:`PreparedData`.

    Parameters
    ----------
    cfg : DataConfig
    df : DataFrame, optional
        Pass an in-memory table instead of reading ``cfg.path`` (useful in notebooks).
    """
    if df is None:
        df = load_table(cfg.path)
        if cfg.metadata_path:
            meta = load_table(cfg.metadata_path)
            df = df.merge(meta, on=cfg.id_column, how="inner")
    df = df.reset_index(drop=True)

    features = select_feature_columns(df, cfg)
    aux_cols = [a if isinstance(a, str) else a["column"] if isinstance(a, dict) else a.column for a in cfg.aux]
    if cfg.dropna:
        df = df.dropna(subset=features + aux_cols).reset_index(drop=True)

    X = apply_steps(df[features].astype(float), cfg.preprocessing)
    U, aux_names = encode_auxiliary(df, cfg.aux, combine=cfg.aux_combine)
    ids = df[cfg.id_column].tolist() if cfg.id_column and cfg.id_column in df else list(range(len(df)))
    return PreparedData(
        X=X.to_numpy(dtype=np.float32), U=U, feature_names=list(X.columns), aux_names=aux_names,
        sample_ids=ids, frame=df,
    )
