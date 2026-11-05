"""
Encoding of the **auxiliary variables u** (age, sex, diet, ...).

The choice of ``u`` is *the* modelling decision of the iVAE: identifiability
(Theorem 1 of Khemakhem et al. 2020) only holds if the distribution of the
hidden factors **changes enough across values of u**. This module turns raw
metadata columns into the numeric matrix ``U`` fed to the model, and makes it
easy to try different hypotheses ("is diet a good auxiliary variable?").

Each auxiliary column is described by an :class:`AuxSpec`::

    aux:
      - {column: age_group, type: categorical}
      - {column: diet,      type: categorical}
      - {column: age,       type: continuous}          # standardised
      - {column: bmi,       type: continuous, bins: 4} # quantile-binned -> one-hot

Two encodings are supported:

* ``combine: false`` (default): concatenate the one-hot / standardised columns.
  The prior network (an MLP) can still learn interactions.
* ``combine: true``: all (categorical or binned) columns are crossed into a
  single "segment" variable (e.g. age_group x diet = 10 segments) and one-hot
  encoded. This matches the segment-wise setting of the paper exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class AuxSpec:
    """How to encode one metadata column.

    Attributes
    ----------
    column : str
        Column name in the data table.
    type : {"categorical", "continuous"}
        Categorical columns are one-hot encoded. Continuous ones are
        standardised, or quantile-binned then one-hot encoded if ``bins`` is set.
    bins : int, optional
        Number of quantile bins for a continuous column.
    """

    column: str
    type: str = "categorical"
    bins: Optional[int] = None

    @classmethod
    def from_any(cls, spec) -> "AuxSpec":
        """Build from a dict, a string (categorical column name) or an AuxSpec."""
        if isinstance(spec, AuxSpec):
            return spec
        if isinstance(spec, str):
            return cls(column=spec)
        return cls(**spec)


def _as_categorical(df: pd.DataFrame, spec: AuxSpec) -> pd.Series:
    col = df[spec.column]
    if spec.type == "continuous" and spec.bins:
        return pd.qcut(col, q=spec.bins, duplicates="drop").astype(str).rename(spec.column)
    return col.astype(str)


def encode_auxiliary(df: pd.DataFrame, specs: List, combine: bool = False) -> Tuple[np.ndarray, List[str]]:
    """Encode metadata columns into the auxiliary matrix ``U``.

    Parameters
    ----------
    df : DataFrame
        Table that contains the metadata columns.
    specs : list
        List of :class:`AuxSpec` (or dicts / column-name strings). An **empty
        list** returns a ``(n, 0)`` matrix, which makes the IVAE a plain VAE.
    combine : bool
        Cross all categorical/binned columns into one segment variable.

    Returns
    -------
    U : ndarray, shape (n_samples, aux_dim), float32
    names : list of str
        One name per column of ``U`` (e.g. ``diet=vegetarian``).
    """
    specs = [AuxSpec.from_any(s) for s in specs or []]
    n = len(df)
    if not specs:
        return np.zeros((n, 0), dtype=np.float32), []

    blocks, names = [], []
    if combine:
        cont = [s for s in specs if s.type == "continuous" and not s.bins]
        if cont:
            raise ValueError("combine=True needs categorical or binned columns only "
                             f"(got continuous: {[s.column for s in cont]}).")
        seg = _as_categorical(df, specs[0])
        for s in specs[1:]:
            seg = seg + " & " + _as_categorical(df, s)
        dummies = pd.get_dummies(seg, prefix="segment", prefix_sep="=")
        blocks.append(dummies.to_numpy(dtype=np.float32))
        names += list(dummies.columns)
    else:
        for s in specs:
            if s.type == "continuous" and not s.bins:
                col = df[s.column].astype(float)
                blocks.append(((col - col.mean()) / (col.std() or 1.0)).to_numpy(np.float32)[:, None])
                names.append(s.column)
            elif s.type in ("categorical", "continuous"):
                dummies = pd.get_dummies(_as_categorical(df, s), prefix=s.column, prefix_sep="=")
                blocks.append(dummies.to_numpy(dtype=np.float32))
                names += list(dummies.columns)
            else:
                raise ValueError(f"Unknown aux type '{s.type}' for column '{s.column}'.")
    return np.concatenate(blocks, axis=1), names


def describe_auxiliary(df: pd.DataFrame, specs: List) -> pd.DataFrame:
    """Quick summary (number of levels, smallest group size) to sanity-check a choice of u.

    Rule of thumb from the theory: with a Gaussian prior and ``d`` latent
    factors you want **at least d + 1 distinct values / segments of u**, each with
    enough samples to estimate a variance.
    """
    rows = []
    for s in [AuxSpec.from_any(s) for s in specs or []]:
        if s.type == "continuous" and not s.bins:
            rows.append(dict(column=s.column, type=s.type, n_levels=np.nan, min_group_size=np.nan))
        else:
            counts = _as_categorical(df, s).value_counts()
            rows.append(dict(column=s.column, type=s.type, n_levels=len(counts), min_group_size=int(counts.min())))
    return pd.DataFrame(rows)
