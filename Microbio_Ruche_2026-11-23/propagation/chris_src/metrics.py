"""
Evaluation metrics.

* **Latent recovery** (synthetic data only): MCC, the standard metric of the
  nonlinear-ICA / iVAE literature (same definition as ``iVAE-master/metrics/mcc.py``).
* **Graph recovery** (synthetic data only): skeleton precision / recall / F1,
  structural Hamming distance, and the list of spurious / missing edges.

Graph convention used throughout the package (CPDAG-style adjacency matrix)::

    A[i, j] = 1 and A[j, i] = 0   ->  i -> j   (directed)
    A[i, j] = 1 and A[j, i] = 1   ->  i -- j   (undirected / orientation unknown)
    A[i, j] = 0 and A[j, i] = 0   ->  no edge
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr


# ----------------------------------------------------------------------------
# Latent recovery
# ----------------------------------------------------------------------------
def correlation_matrix(z_true: np.ndarray, z_est: np.ndarray, method: str = "pearson") -> np.ndarray:
    """|corr(z_true[:, i], z_est[:, j])|, shape (k_true, k_est)."""
    k = z_true.shape[1]
    if method == "pearson":
        cc = np.corrcoef(z_true, z_est, rowvar=False)[:k, k:]
    elif method == "spearman":
        rho = spearmanr(z_true, z_est)[0]
        if np.ndim(rho) == 0:            # exactly two columns: scipy returns a scalar
            rho = np.array([[1.0, rho], [rho, 1.0]])
        cc = rho[:k, k:]
    else:
        raise ValueError("method must be 'pearson' or 'spearman'")
    return np.abs(np.nan_to_num(cc))


def match_latents(z_true: np.ndarray, z_est: np.ndarray, method: str = "pearson") -> Tuple[np.ndarray, np.ndarray]:
    """Best one-to-one matching between true and estimated latents (Hungarian algorithm).

    Returns
    -------
    (rows, cols) : index arrays, ``z_true[:, rows[i]]`` is matched with ``z_est[:, cols[i]]``.
    """
    cc = correlation_matrix(z_true, z_est, method)
    return linear_sum_assignment(-cc)


def mean_corr_coef(z_true: np.ndarray, z_est: np.ndarray, method: str = "pearson") -> float:
    """Mean Correlation Coefficient (MCC) between true and estimated latents.

    Correlations are computed between all pairs, the best permutation is found,
    and the absolute correlations of matched pairs are averaged. 1 = perfect
    recovery up to permutation / sign / scaling (Pearson) or monotone
    transformation (Spearman).
    """
    cc = correlation_matrix(z_true, z_est, method)
    r, c = linear_sum_assignment(-cc)
    return float(cc[r, c].mean())


# ----------------------------------------------------------------------------
# Graph recovery
# ----------------------------------------------------------------------------
def skeleton(adj: np.ndarray) -> np.ndarray:
    """Symmetric 0/1 adjacency, ignoring orientation."""
    return ((adj + adj.T) > 0).astype(int)


def edge_list(adj: np.ndarray, names: List[str]) -> List[Tuple[str, str, str]]:
    """List of ``(a, b, kind)`` with kind ``"->"`` or ``"--"`` (each undirected edge once)."""
    out = []
    n = adj.shape[0]
    for i in range(n):
        for j in range(n):
            if adj[i, j] and not adj[j, i]:
                out.append((names[i], names[j], "->"))
            elif adj[i, j] and adj[j, i] and i < j:
                out.append((names[i], names[j], "--"))
    return out


def graph_metrics(true_dag: np.ndarray, est: np.ndarray, names: Optional[List[str]] = None) -> Dict:
    """Compare an estimated graph (CPDAG convention) to the true DAG.

    Returns
    -------
    dict with
        ``skeleton_precision``, ``skeleton_recall``, ``skeleton_f1``,
        ``shd`` (missing + extra edges + edges with a wrong / unknown orientation),
        ``n_true_edges``, ``n_est_edges``,
        ``extra_edges`` / ``missing_edges`` (pairs of names, if ``names`` given).
    """
    n = true_dag.shape[0]
    names = names or [str(i) for i in range(n)]
    st, se = skeleton(true_dag), skeleton(est)
    iu = np.triu_indices(n, 1)
    tp = int(((st == 1) & (se == 1))[iu].sum())
    fp = int(((st == 0) & (se == 1))[iu].sum())
    fn = int(((st == 1) & (se == 0))[iu].sum())
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0

    wrong_orient = 0
    for i, j in zip(*iu):
        if st[i, j] and se[i, j]:
            if (true_dag[i, j], true_dag[j, i]) != (est[i, j], est[j, i]):
                wrong_orient += 1
    extra = [(names[i], names[j]) for i, j in zip(*iu) if se[i, j] and not st[i, j]]
    missing = [(names[i], names[j]) for i, j in zip(*iu) if st[i, j] and not se[i, j]]
    return dict(
        skeleton_precision=prec, skeleton_recall=rec, skeleton_f1=f1, shd=fp + fn + wrong_orient,
        n_true_edges=int(st[iu].sum()), n_est_edges=int(se[iu].sum()),
        extra_edges=extra, missing_edges=missing,
    )
