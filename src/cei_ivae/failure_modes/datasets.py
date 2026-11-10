"""
Dataset intake for the graph-corpus pipeline.

A *dataset* is a tabular file (CSV / TSV / parquet), one row per sample. Each
column plays one of three roles:

* **observed variable** -- a node of the causal graph (fed to the iVAE as ``x``
  and to PC);
* **auxiliary candidate** -- may be selected as (part of) ``u`` by an
  auxiliary-variable strategy, never a graph node;
* **ignored** -- id column, explicitly dropped columns.

Roles are **auto-detected** and can be **overridden** by a YAML spec:

* auto-detection: if ``aux_candidates`` is given, every other numeric column is
  observed. Otherwise non-numeric columns and numeric columns with at most
  ``max_aux_levels`` distinct values become auxiliary candidates; the remaining
  numeric columns are observed variables;
* overrides: a *sidecar* file ``<name>.yaml`` next to ``<name>.csv``, an entry of
  a manifest YAML, or CLI flags. Any :class:`DatasetSpec` field can be set.

Every dataset gets a stable id ``<name>-<8 hex of the file's sha256>`` so that
two different files with the same name never collide in the graph corpus, and
re-running on an unchanged file resumes instead of recomputing.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from ..data.dataset import load_table
from ..data.preprocessing import apply_steps
from ..utils import load_yaml

TABLE_SUFFIXES = (".csv", ".tsv", ".txt", ".parquet")


@dataclass
class DatasetSpec:
    """How to read one dataset and assign column roles.

    Attributes
    ----------
    path : str
        Table file.
    name : str, optional
        Human-readable name (defaults to the file stem).
    id_column : str, optional
        Sample-id column (ignored for modelling). Auto: a column named
        ``sample_id``/``id``/``sample`` if present.
    observed : list of str, optional
        Explicit observed variables (graph nodes). Overrides auto-detection.
    observed_prefix, observed_regex : str, optional
        Select observed variables by prefix / regex.
    aux_candidates : list of str, optional
        Columns that strategies may use as ``u``. Overrides auto-detection.
    drop : list of str
        Columns to ignore entirely.
    max_aux_levels : int
        Auto-detection threshold: numeric columns with <= this many distinct
        values are treated as auxiliary candidates.
    continuous_aux : str
        How continuous auxiliary candidates are encoded for the iVAE:
        ``"raw"`` (standardised scalar) or ``"binsK"`` (K quantile bins, one-hot).
    preprocessing : list of dict
        Steps applied to the observed block (see ``cei_ivae.data.preprocessing``).
        Default: standardise only (domain-neutral). Microbiome counts:
        ``filter_prevalence -> clr -> standardize``.
    max_observed : int, optional
        Keep only the ``max_observed`` highest-variance observed variables
        (before standardisation). Recorded in the metadata.
    ground_truth : str, optional
        Path to a ground-truth file (synthetic data). **Only referenced** in the
        metadata (path + hash); never used by this pipeline.
    notes : str
        Free text copied into the metadata.
    """

    path: str
    name: Optional[str] = None
    id_column: Optional[str] = None
    observed: Optional[List[str]] = None
    observed_prefix: Optional[str] = None
    observed_regex: Optional[str] = None
    aux_candidates: Optional[List[str]] = None
    drop: List[str] = field(default_factory=list)
    max_aux_levels: int = 20
    continuous_aux: str = "raw"
    preprocessing: List[dict] = field(default_factory=lambda: [{"name": "standardize"}])
    max_observed: Optional[int] = None
    ground_truth: Optional[str] = None
    notes: str = ""

    @classmethod
    def from_dict(cls, d: dict, base_dir: Optional[Path] = None) -> "DatasetSpec":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"Unknown dataset-spec keys: {sorted(unknown)}")
        d = dict(d)
        if base_dir is not None:  # paths in a YAML are relative to that YAML
            for k in ("path", "ground_truth"):
                if d.get(k) and not Path(d[k]).is_absolute():
                    d[k] = str((base_dir / d[k]).resolve())
        return cls(**d)

    def to_dict(self) -> dict:
        return asdict(self)


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------
# Finding datasets
# ----------------------------------------------------------------------------
def collect_specs(inputs: List[str], overrides: Optional[dict] = None) -> List[DatasetSpec]:
    """Turn CLI inputs into dataset specs.

    Each input can be

    * a table file (``.csv``...) -- a sidecar ``<stem>.yaml`` next to it is applied if present;
    * a directory -- every table file inside (non-recursive), with sidecars;
    * a manifest ``.yaml`` with a top-level ``datasets:`` list of spec dicts.

    ``overrides`` (e.g. ``{"aux_candidates": [...]}`` from the CLI) are applied
    last, to every dataset.
    """
    specs: List[DatasetSpec] = []
    for inp in inputs:
        p = Path(inp)
        if p.is_dir():
            files = sorted(f for f in p.iterdir() if f.suffix in TABLE_SUFFIXES)
            specs += [_spec_from_table(f) for f in files]
        elif p.suffix in (".yaml", ".yml"):
            man = load_yaml(p)
            if "datasets" not in man:
                raise ValueError(f"{p}: a manifest needs a top-level 'datasets:' list")
            specs += [DatasetSpec.from_dict(d, base_dir=p.parent) for d in man["datasets"]]
        elif p.suffix in TABLE_SUFFIXES:
            specs.append(_spec_from_table(p))
        else:
            raise ValueError(f"Don't know how to read input '{inp}'")
    if overrides:
        specs = [DatasetSpec(**{**s.to_dict(), **overrides}) for s in specs]
    return specs


def _spec_from_table(path: Path) -> DatasetSpec:
    for side in (path.with_suffix(".yaml"), path.with_suffix(".yml")):
        if side.exists():
            d = load_yaml(side) or {}
            d.setdefault("path", path.name)
            return DatasetSpec.from_dict(d, base_dir=path.parent)
    return DatasetSpec(path=str(path))


# ----------------------------------------------------------------------------
# Loading + role resolution
# ----------------------------------------------------------------------------
@dataclass
class LoadedDataset:
    """A dataset ready for the grid runner.

    Attributes
    ----------
    spec : DatasetSpec
    dataset_id : str
        ``<name>-<sha8>``.
    frame : DataFrame
        Raw table (rows with missing observed values dropped).
    X : ndarray (n, p), float32
        Pre-processed observed block.
    observed : list of str
        Observed variable names (graph nodes), after filtering.
    aux_candidates : list of str
    aux_types : dict
        ``{column: "categorical" | "continuous"}`` (auto-detected).
    sha256 : str
    descriptors : dict
        Data-level descriptors (see :func:`describe_observed`) -- the first
        candidate "signals" for the later failure-mode analysis.
    roles_source : str
        ``"auto"`` or ``"spec"`` (how roles were decided).
    """

    spec: DatasetSpec
    dataset_id: str
    frame: pd.DataFrame
    X: np.ndarray
    observed: List[str]
    aux_candidates: List[str]
    aux_types: dict
    sha256: str
    descriptors: dict
    roles_source: str

    @property
    def name(self) -> str:
        return self.spec.name or Path(self.spec.path).stem


def _is_aux_like(s: pd.Series, max_levels: int) -> bool:
    return (not pd.api.types.is_numeric_dtype(s)) or s.nunique(dropna=True) <= max_levels


def resolve_roles(df: pd.DataFrame, spec: DatasetSpec):
    """Return ``(id_column, observed, aux_candidates, source)`` for a table."""
    id_col = spec.id_column
    if id_col is None:
        id_col = next((c for c in df.columns if str(c).lower() in ("sample_id", "id", "sample", "sampleid")), None)
    pool = [c for c in df.columns if c != id_col and c not in set(spec.drop)]

    explicit_obs = spec.observed or spec.observed_prefix or spec.observed_regex
    if spec.observed:
        observed = list(spec.observed)
    elif spec.observed_prefix:
        observed = [c for c in pool if str(c).startswith(spec.observed_prefix)]
    elif spec.observed_regex:
        import re
        observed = [c for c in pool if re.search(spec.observed_regex, str(c))]
    else:
        observed = None

    if spec.aux_candidates is not None:
        aux = list(spec.aux_candidates)
        if observed is None:
            observed = [c for c in pool if c not in aux and pd.api.types.is_numeric_dtype(df[c])]
    else:
        if observed is None:
            aux = [c for c in pool if _is_aux_like(df[c], spec.max_aux_levels)]
            observed = [c for c in pool if c not in aux]
        else:
            aux = [c for c in pool if c not in observed and _is_aux_like(df[c], spec.max_aux_levels)]

    missing = [c for c in observed + aux if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")
    non_num = [c for c in observed if not pd.api.types.is_numeric_dtype(df[c])]
    if non_num:
        raise ValueError(f"Observed variables must be numeric: {non_num}")
    if len(observed) < 2:
        raise ValueError(f"Need at least 2 observed variables, got {observed}")
    overlap = set(observed) & set(aux)
    if overlap:
        raise ValueError(f"Columns cannot be both observed and auxiliary: {sorted(overlap)}")
    source = "spec" if (explicit_obs or spec.aux_candidates is not None) else "auto"
    return id_col, observed, aux, source


def describe_observed(X: np.ndarray, raw: Optional[pd.DataFrame] = None) -> dict:
    """Cheap data-level descriptors of the observed block.

    These are recorded once per dataset so that the later failure-mode analysis
    can relate graph quality to properties of the data:
    sample size, dimension, dependence strength, conditioning, non-Gaussianity,
    sparsity.
    """
    n, p = X.shape
    C = np.corrcoef(X, rowvar=False)
    off = np.abs(C[np.triu_indices(p, 1)])
    eig = np.clip(np.linalg.eigvalsh(C), 1e-12, None)
    d = dict(
        n_samples=int(n), n_observed=int(p), n_over_p=float(n / p),
        mean_abs_corr=float(np.nanmean(off)), max_abs_corr=float(np.nanmax(off)),
        frac_abs_corr_gt_0_3=float(np.nanmean(off > 0.3)),
        corr_condition_number=float(eig.max() / eig.min()),
        mean_abs_skew=float(np.nanmean(np.abs(stats.skew(X, axis=0)))),
        mean_excess_kurtosis=float(np.nanmean(stats.kurtosis(X, axis=0))),
    )
    if raw is not None:
        d["frac_zeros_raw"] = float((raw.to_numpy() == 0).mean())
    return d


def load_dataset(spec: DatasetSpec) -> LoadedDataset:
    """Read the table, resolve roles, pre-process the observed block, compute descriptors."""
    df = load_table(spec.path)
    id_col, observed, aux, source = resolve_roles(df, spec)
    df = df.dropna(subset=observed).reset_index(drop=True)

    raw = df[observed].astype(float)
    filtered_out = []
    if spec.max_observed and len(observed) > spec.max_observed:
        keep = raw.var().sort_values(ascending=False).index[: spec.max_observed]
        filtered_out = [c for c in observed if c not in set(keep)]
        observed = [c for c in observed if c in set(keep)]
        raw = raw[observed]
    Xdf = apply_steps(raw, spec.preprocessing)
    observed = list(Xdf.columns)  # preprocessing may drop columns (prevalence filter)
    X = Xdf.to_numpy(dtype=np.float32)

    aux_types = {c: ("continuous" if (pd.api.types.is_numeric_dtype(df[c])
                                     and df[c].nunique() > spec.max_aux_levels) else "categorical")
                 for c in aux}
    sha = file_sha256(spec.path)
    name = spec.name or Path(spec.path).stem
    desc = describe_observed(X, raw[observed])
    desc["n_filtered_out"] = len(filtered_out)
    return LoadedDataset(spec=spec, dataset_id=f"{name}-{sha[:8]}", frame=df, X=X, observed=observed,
                         aux_candidates=aux, aux_types=aux_types, sha256=sha, descriptors=desc,
                         roles_source=source)
