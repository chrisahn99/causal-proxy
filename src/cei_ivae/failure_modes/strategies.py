"""
Parameter-selection **strategies**: reproducible heuristics instead of ad-hoc choices.

Every configurable choice of the pipeline is expressed as a short *strategy
string* (stored verbatim in the metadata and the ledger) that is resolved
deterministically on a given dataset. Later analyses can then ask questions like
"does ``top1:hetero`` fail less than ``random1``?" instead of "does
``u = diet`` fail on dataset 7?".

Auxiliary variable(s) ``u``
---------------------------
==================  ==========================================================
``none``            no u: plain VAE (non-identifiable control)
``all``             every auxiliary candidate
``each``            expands into one ``col:<c>`` run per candidate
``col:a+b``         explicit, user-chosen columns
``top<k>:<score>``  the k candidates with the highest score
``bottom<k>:<score>`` the k lowest (negative control)
``random<k>``       k random candidates (seeded by dataset id + run seed; control)
==================  ==========================================================

Scores of a candidate column ``c`` w.r.t. the observed block ``X``
(continuous candidates are quantile-binned for scoring):

* ``hetero`` -- *variance modulation*: mean over variables of the std (across
  levels of c) of the log within-level variance. This is the iVAE
  identifiability assumption (u must change the variances of the factors).
* ``mi`` -- mean mutual information I(X_j; c) (sklearn kNN estimator).
* ``entropy`` -- entropy of the level distribution of c (many balanced
  segments; Theorem 1 needs >= latent_dim + 1 segments).
* ``elbo`` -- held-out ELBO of a short *probe* iVAE trained with u = c
  (model-based; the most expensive).

Latent dimension ``k``
----------------------
========================  ====================================================
``fixed:<k>``             k given
``elbo:<lo>-<hi>[@tol]``  probe iVAEs for every k in range; pick the smallest k
                          whose held-out -ELBO is within ``tol`` (relative,
                          default 0.01) of the best (parsimonious ELBO rule)
``active:<kmax>[@thr]``   probe iVAE with kmax latents; k = number of *active*
                          units (KL > thr nats, default 0.05)
``pca:<frac>``            smallest k explaining ``frac`` of the variance of X
``kaiser``                number of correlation eigenvalues > 1
``eigengap``              position of the largest gap in correlation eigenvalues
========================  ====================================================

``k`` is always clipped to ``[1, n_observed - 1]`` (clipping is recorded).

PC conditioning-set cap ``max_k``
---------------------------------
``auto`` -> unlimited if the graph has <= 20 nodes, 3 if <= 50, else 2.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import entropy as _entropy

from .datasets import LoadedDataset

AUX_SCORES = ("hetero", "mi", "entropy", "elbo")
_TOPK = re.compile(r"^(top|bottom)(\d+):(\w+)$")
_RAND = re.compile(r"^random(\d+)$")


# ----------------------------------------------------------------------------
# Candidate scores
# ----------------------------------------------------------------------------
def candidate_labels(ds: LoadedDataset, col: str, bins: int = 5) -> np.ndarray:
    """Integer level codes of a candidate (continuous ones -> quantile bins)."""
    s = ds.frame[col]
    if ds.aux_types.get(col) == "continuous":
        s = pd.qcut(s, q=bins, duplicates="drop")
    return pd.Series(s).astype(str).factorize()[0]


def score_hetero(X: np.ndarray, labels: np.ndarray, min_group: int = 10) -> float:
    """Variance-modulation score (std across levels of log within-level variances, averaged over variables)."""
    levels = [l for l in np.unique(labels) if (labels == l).sum() >= min_group]
    if len(levels) < 2:
        return 0.0
    logv = np.stack([np.log(X[labels == l].var(axis=0) + 1e-8) for l in levels])  # (L, p)
    return float(logv.std(axis=0).mean())


def score_mi(X: np.ndarray, labels: np.ndarray, max_samples: int = 3000, seed: int = 0) -> float:
    """Mean mutual information between each observed variable and the candidate (nats)."""
    from sklearn.feature_selection import mutual_info_classif
    if len(np.unique(labels)) < 2:
        return 0.0
    idx = np.random.default_rng(seed).permutation(len(X))[:max_samples]
    return float(mutual_info_classif(X[idx], labels[idx], random_state=seed).mean())


def score_entropy(labels: np.ndarray) -> float:
    """Entropy (nats) of the candidate's level proportions."""
    return float(_entropy(np.bincount(labels) / len(labels)))


@dataclass
class ScoreBook:
    """Caches per-dataset candidate scores (computed once, reused by all runs).

    ``elbo_fn(cols) -> held-out -ELBO`` is injected by the runner (it needs to
    train probe models).
    """

    ds: LoadedDataset
    elbo_fn: Optional[Callable[[List[str]], float]] = None
    _cache: Dict[Tuple[str, str], float] = field(default_factory=dict)

    def score(self, col: str, kind: str) -> float:
        key = (col, kind)
        if key not in self._cache:
            if kind == "elbo":
                if self.elbo_fn is None:
                    raise RuntimeError("elbo score needs a probe trainer")
                self._cache[key] = -float(self.elbo_fn([col]))   # higher = better
            else:
                lab = candidate_labels(self.ds, col)
                self._cache[key] = {"hetero": lambda: score_hetero(self.ds.X, lab),
                                    "mi": lambda: score_mi(self.ds.X, lab),
                                    "entropy": lambda: score_entropy(lab)}[kind]()
        return self._cache[key]

    def table(self, kinds=("hetero", "mi", "entropy")) -> Dict[str, Dict[str, float]]:
        """All (cheap) scores of all candidates: ``{col: {score: value}}``."""
        return {c: {k: self.score(c, k) for k in kinds} for c in self.ds.aux_candidates}


# ----------------------------------------------------------------------------
# Auxiliary-variable strategies
# ----------------------------------------------------------------------------
def validate_aux_strategy(s: str) -> None:
    if s in ("none", "all", "each") or s.startswith("col:") or _RAND.match(s):
        return
    m = _TOPK.match(s)
    if m and m.group(3) in AUX_SCORES:
        return
    raise ValueError(f"Unknown auxiliary strategy '{s}'")


def expand_aux_strategies(strategies: List[str], candidates: List[str]) -> List[str]:
    """Replace ``each`` by one ``col:<c>`` per candidate; drop duplicates (order kept).

    Without candidates only ``none`` survives.
    """
    out: List[str] = []
    for s in strategies:
        validate_aux_strategy(s)
        new = [f"col:{c}" for c in candidates] if s == "each" else [s]
        out += [x for x in new if x not in out]
    if not candidates:
        out = ["none"] if "none" in out or out else []
    return out


def resolve_aux(strategy: str, book: ScoreBook, seed: int) -> Tuple[List[str], dict]:
    """Resolve a strategy string to a list of columns (+ details for the metadata)."""
    cands = book.ds.aux_candidates
    if strategy == "none":
        return [], {}
    if strategy == "all":
        return list(cands), {}
    if strategy.startswith("col:"):
        cols = strategy[4:].split("+")
        bad = [c for c in cols if c not in cands]
        if bad:
            raise ValueError(f"{strategy}: not auxiliary candidates: {bad}")
        return cols, {}
    m = _RAND.match(strategy)
    if m:
        # seeded by (dataset, run seed): reproducible, but independent across datasets
        import hashlib
        rseed = int(hashlib.sha1(f"{book.ds.dataset_id}:{seed}".encode()).hexdigest()[:8], 16)
        k = min(int(m.group(1)), len(cands))
        cols = list(np.random.default_rng(rseed).choice(cands, size=k, replace=False))
        return sorted(cols, key=cands.index), {"random_seed": rseed}
    m = _TOPK.match(strategy)
    if m:
        direction, k, kind = m.group(1), int(m.group(2)), m.group(3)
        scores = {c: book.score(c, kind) for c in cands}
        ranked = sorted(cands, key=lambda c: scores[c], reverse=(direction == "top"))
        return ranked[:min(k, len(cands))], {"scores": scores, "score": kind}
    raise ValueError(f"Unknown auxiliary strategy '{strategy}'")


# ----------------------------------------------------------------------------
# Latent-dimension strategies
# ----------------------------------------------------------------------------
def validate_latent_strategy(s: str) -> None:
    ok = (re.match(r"^fixed:\d+$", s) or re.match(r"^elbo:\d+-\d+(@[\d.]+)?$", s)
          or re.match(r"^active:\d+(@[\d.]+)?$", s) or re.match(r"^pca:(0?\.\d+|1(\.0)?)$", s)
          or s in ("kaiser", "eigengap"))
    if not ok:
        raise ValueError(f"Unknown latent-dimension strategy '{s}'")


def _corr_eigs(X: np.ndarray) -> np.ndarray:
    return np.sort(np.linalg.eigvalsh(np.corrcoef(X, rowvar=False)))[::-1]


def resolve_latent_dim(strategy: str, X: np.ndarray,
                       probe_elbo: Optional[Callable[[int], float]] = None,
                       probe_active: Optional[Callable[[int], np.ndarray]] = None) -> Tuple[int, dict]:
    """Resolve a latent-dimension strategy to an integer k (+ details).

    ``probe_elbo(k) -> held-out -ELBO`` and ``probe_active(kmax) -> per-unit KL``
    are injected by the runner (they train probe iVAEs with the run's u).
    """
    p = X.shape[1]
    info: dict = {}
    if strategy.startswith("fixed:"):
        k = int(strategy.split(":")[1])
    elif strategy.startswith("elbo:"):
        body, _, tol = strategy[5:].partition("@")
        lo, hi = map(int, body.split("-"))
        tol = float(tol) if tol else 0.01
        ks = list(range(max(1, lo), min(hi, p - 1) + 1))
        elbos = {kk: float(probe_elbo(kk)) for kk in ks}
        best = min(elbos.values())
        k = min(kk for kk, v in elbos.items() if v <= best + tol * abs(best))
        info = {"probe_neg_elbo": elbos, "tol": tol}
    elif strategy.startswith("active:"):
        body, _, thr = strategy[7:].partition("@")
        kmax, thr = min(int(body), p - 1), float(thr) if thr else 0.05
        kl = np.asarray(probe_active(kmax))
        k = int((kl > thr).sum())
        info = {"probe_kl_per_unit": kl.round(4).tolist(), "threshold": thr, "kmax": kmax}
    elif strategy.startswith("pca:"):
        frac = float(strategy[4:])
        ev = _corr_eigs(X)
        cum = np.cumsum(ev) / ev.sum()
        k = int(np.searchsorted(cum, frac) + 1)
        info = {"explained": cum[:10].round(4).tolist()}
    elif strategy == "kaiser":
        ev = _corr_eigs(X)
        k = int((ev > 1).sum())
        info = {"eigenvalues": ev[:10].round(4).tolist()}
    elif strategy == "eigengap":
        ev = _corr_eigs(X)
        gaps = ev[:-1] - ev[1:]
        k = int(np.argmax(gaps) + 1)
        info = {"eigenvalues": ev[:10].round(4).tolist()}
    else:
        raise ValueError(f"Unknown latent-dimension strategy '{strategy}'")
    clipped = int(min(max(k, 1), p - 1))
    info["clipped"] = clipped != k
    return clipped, info


def resolve_max_k(setting, n_nodes: int) -> Optional[int]:
    """``"auto"`` -> None (unlimited) for <= 20 nodes, 3 for <= 50, else 2; ints / None pass through."""
    if setting != "auto":
        return None if setting in (None, "none", -1) else int(setting)
    if n_nodes <= 20:
        return None
    return 3 if n_nodes <= 50 else 2
