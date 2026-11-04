"""
Pre-processing of the abundance table (the ``x`` of the iVAE).

Microbiome abundance tables are **compositional** (each sample's counts sum to
the sequencing depth, which carries no biological information), **sparse**
(many zeros) and **heavy-tailed**. The standard recipe is::

    raw counts -> prevalence filter -> pseudocount -> CLR -> standardise

All functions here take and return ``pandas.DataFrame`` (rows = samples,
columns = taxa) so column names are never lost. They are composed by
:func:`apply_steps`, which is what the config files use::

    preprocessing:
      - {name: filter_prevalence, min_prevalence: 0.1}
      - {name: clr, pseudocount: 0.5}
      - {name: standardize}

For the toy data (already log-scale, Gaussian) only ``standardize`` is used.
"""

from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np
import pandas as pd


def filter_prevalence(X: pd.DataFrame, min_prevalence: float = 0.1, min_abundance: float = 0.0) -> pd.DataFrame:
    """Keep taxa whose value is ``> min_abundance`` in at least ``min_prevalence`` of the samples."""
    keep = (X > min_abundance).mean(axis=0) >= min_prevalence
    return X.loc[:, keep]


def closure(X: pd.DataFrame) -> pd.DataFrame:
    """Rescale every row to sum to one (counts -> relative abundances)."""
    return X.div(X.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)


def clr(X: pd.DataFrame, pseudocount: float = 0.5) -> pd.DataFrame:
    """Centred log-ratio transform: ``log(x + c) - mean_j log(x_j + c)`` per sample.

    The usual way to move compositional data to real space. Note that CLR rows
    sum to zero, which induces a (weak) negative dependence between taxa -- keep
    it in mind when interpreting partial correlations / CI tests.
    """
    L = np.log(X + pseudocount)
    return L.sub(L.mean(axis=1), axis=0)


def log1p(X: pd.DataFrame) -> pd.DataFrame:
    """``log(1 + x)``."""
    return np.log1p(X)


def standardize(X: pd.DataFrame) -> pd.DataFrame:
    """Zero mean, unit variance per column (constant columns are left centred)."""
    std = X.std(axis=0).replace(0, 1.0)
    return (X - X.mean(axis=0)) / std


PREPROCESSING_STEPS: Dict[str, Callable[..., pd.DataFrame]] = {
    "filter_prevalence": filter_prevalence,
    "closure": closure,
    "clr": clr,
    "log1p": log1p,
    "standardize": standardize,
}


def apply_steps(X: pd.DataFrame, steps: List[dict] | None) -> pd.DataFrame:
    """Apply a list of pre-processing steps in order.

    Parameters
    ----------
    X : DataFrame
        Raw abundance table.
    steps : list of dict
        Each dict has a ``name`` (key of :data:`PREPROCESSING_STEPS`) and the
        keyword arguments of that function, e.g. ``{"name": "clr", "pseudocount": 1}``.

    To add your own step, write a ``DataFrame -> DataFrame`` function and
    register it in :data:`PREPROCESSING_STEPS`.
    """
    for step in steps or []:
        step = dict(step)
        name = step.pop("name")
        if name not in PREPROCESSING_STEPS:
            raise ValueError(f"Unknown preprocessing step '{name}'. Available: {list(PREPROCESSING_STEPS)}")
        X = PREPROCESSING_STEPS[name](X, **step)
    return X
