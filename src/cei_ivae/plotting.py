"""
Plots used by the notebook and the scripts (matplotlib only).

* :func:`plot_training_history` -- loss / KL / MCC curves.
* :func:`plot_latents_vs_truth` -- matched scatter plots (synthetic data).
* :func:`plot_latents_by_aux`  -- latent space coloured by an auxiliary variable.
* :func:`plot_graph`           -- causal graph; if the true DAG is given, edges are
  coloured green (true), red (spurious) and missing true edges are dotted grey.
* :func:`plot_loadings`        -- heat-map of latent -> microbe loadings.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from .metrics import correlation_matrix, match_latents, skeleton

COLORS = dict(true="#2e7d32", spurious="#c62828", missing="#9e9e9e", neutral="#455a64",
              feature="#e3f2fd", latent="#ffe0b2", latent_edge="#ef6c00")


def plot_training_history(history: Dict[str, List[float]], axes=None):
    """Loss (train/val), KL and (if logged) MCC per epoch."""
    keys = [("train_loss", "val_loss"), ("kl",)] + ([("mcc",)] if "mcc" in history else [])
    if axes is None:
        _, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.2))
    for ax, ks in zip(np.atleast_1d(axes), keys):
        for k in ks:
            ax.plot(history[k], label=k)
        ax.set_xlabel("epoch")
        ax.set_title(" / ".join(ks))
        if len(ks) > 1:
            ax.legend()
    plt.tight_layout()
    return axes


def plot_latents_vs_truth(z_true: np.ndarray, z_est: np.ndarray, true_names: Optional[List[str]] = None,
                          max_points: int = 2000, seed: int = 0):
    """One scatter per matched pair (true factor vs best-matching latent)."""
    rows, cols = match_latents(z_true, z_est)
    cc = correlation_matrix(z_true, z_est)
    true_names = true_names or [f"H{i + 1}" for i in range(z_true.shape[1])]
    idx = np.random.default_rng(seed).permutation(len(z_true))[:max_points]
    fig, axes = plt.subplots(1, len(rows), figsize=(3.4 * len(rows), 3.2))
    for ax, r, c in zip(np.atleast_1d(axes), rows, cols):
        ax.scatter(z_true[idx, r], z_est[idx, c], s=4, alpha=0.4)
        ax.set_xlabel(f"true {true_names[r]}")
        ax.set_ylabel(f"estimated z{c + 1}")
        ax.set_title(f"|corr| = {cc[r, c]:.3f}")
    plt.tight_layout()
    return fig


def plot_latents_by_aux(Z: np.ndarray, labels, dims=(0, 1), max_points: int = 3000, ax=None, title: str = ""):
    """2-D view of the latent space coloured by a (categorical) auxiliary variable."""
    labels = pd.Series(labels).astype(str).to_numpy()
    idx = np.random.default_rng(0).permutation(len(Z))[:max_points]
    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 4))
    for lab in np.unique(labels[idx]):
        m = labels[idx] == lab
        ax.scatter(Z[idx][m, dims[0]], Z[idx][m, dims[1]], s=4, alpha=0.5, label=lab)
    ax.set_xlabel(f"z{dims[0] + 1}")
    ax.set_ylabel(f"z{dims[1] + 1}")
    ax.set_title(title)
    ax.legend(markerscale=3, fontsize=7, loc="best")
    return ax


def plot_loadings(loadings: pd.DataFrame, true_adj_hidden: Optional[np.ndarray] = None, ax=None, title="Decoder loadings"):
    """Heat-map of the (features x latents) loading matrix.

    If ``true_adj_hidden`` (n_hidden x n_features) is given, it is shown next to it
    for comparison (columns of the two panels are not matched / permuted).
    """
    n_panels = 2 if true_adj_hidden is not None else 1
    if ax is None:
        _, ax = plt.subplots(1, n_panels, figsize=(3 + 2.2 * n_panels, 0.35 * len(loadings) + 1.5))
    axes = np.atleast_1d(ax)
    im = axes[0].imshow(loadings.values, cmap="Oranges", vmin=0, vmax=1, aspect="auto")
    axes[0].set_yticks(range(len(loadings)), loadings.index)
    axes[0].set_xticks(range(loadings.shape[1]), loadings.columns)
    axes[0].set_title(title)
    plt.colorbar(im, ax=axes[0], fraction=0.05)
    if true_adj_hidden is not None:
        axes[1].imshow(true_adj_hidden.T, cmap="Greys", vmin=0, vmax=1, aspect="auto")
        axes[1].set_yticks(range(len(loadings)), loadings.index)
        axes[1].set_xticks(range(true_adj_hidden.shape[0]), [f"H{k + 1}" for k in range(true_adj_hidden.shape[0])])
        axes[1].set_title("true H -> microbe")
    plt.tight_layout()
    return axes


def plot_graph(adj: np.ndarray, names: List[str], true_adj: Optional[np.ndarray] = None,
               latent_names: Optional[List[str]] = None, ax=None, title: str = "", pos: Optional[dict] = None,
               show_missing: bool = True):
    """Draw a causal graph (CPDAG convention, see :mod:`cei_ivae.metrics`).

    Parameters
    ----------
    adj : ndarray (n, n)
    names : list of str
    true_adj : ndarray, optional
        True DAG over ``names`` (latent rows/cols ignored if absent from truth:
        give it with zeros for latent nodes). Enables green/red colouring.
    latent_names : list of str, optional
        Nodes drawn as orange dashed circles (iVAE latents / hidden factors).
    pos : dict, optional
        Fixed node positions (reuse the returned one to compare graphs).

    Returns
    -------
    pos : dict -- node positions (pass them to the next call for aligned plots).
    """
    latent_names = set(latent_names or [])
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 5.5))
    G = nx.DiGraph()
    G.add_nodes_from(names)
    if pos is None:
        feats = [n for n in names if n not in latent_names]
        pos = nx.circular_layout(feats)
        lat = [n for n in names if n in latent_names]
        for i, n in enumerate(lat):
            pos[n] = np.array([0.45 * np.cos(2 * np.pi * i / max(len(lat), 1)),
                               0.45 * np.sin(2 * np.pi * i / max(len(lat), 1))])
    st = skeleton(true_adj) if true_adj is not None else None
    n = len(names)
    for i in range(n):
        for j in range(n):
            if not adj[i, j]:
                continue
            undirected = adj[j, i] == 1
            if undirected and j < i:
                continue
            a, b = names[i], names[j]
            if a in latent_names or b in latent_names:
                color = COLORS["latent_edge"]
            elif st is not None:
                color = COLORS["true"] if st[i, j] else COLORS["spurious"]
            else:
                color = COLORS["neutral"]
            nx.draw_networkx_edges(G, pos, edgelist=[(a, b)], ax=ax, edge_color=color, width=2,
                                   arrows=True, arrowstyle="-" if undirected else "-|>", arrowsize=14,
                                   node_size=900, connectionstyle="arc3,rad=0.05")
    if st is not None and show_missing:
        se = skeleton(adj)
        for i in range(n):
            for j in range(i + 1, n):
                if st[i, j] and not se[i, j]:
                    nx.draw_networkx_edges(G, pos, edgelist=[(names[i], names[j])], ax=ax, style="dotted",
                                           edge_color=COLORS["missing"], width=1.5, arrows=False, node_size=900)
    feats = [x for x in names if x not in latent_names]
    nx.draw_networkx_nodes(G, pos, nodelist=feats, node_color=COLORS["feature"], edgecolors="#1565c0",
                           node_size=900, ax=ax)
    if latent_names:
        nx.draw_networkx_nodes(G, pos, nodelist=[x for x in names if x in latent_names], node_color=COLORS["latent"],
                               edgecolors=COLORS["latent_edge"], linewidths=2, node_size=900, ax=ax)
    labels = {x: x.replace("taxon_", "t") for x in names}
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=9, ax=ax)
    ax.set_title(title)
    ax.axis("off")
    return pos


def graph_legend(ax):
    """Add a legend explaining the edge colours of :func:`plot_graph`."""
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=COLORS["true"], lw=2, label="true edge"),
               Line2D([0], [0], color=COLORS["spurious"], lw=2, label="spurious edge"),
               Line2D([0], [0], color=COLORS["missing"], lw=1.5, ls=":", label="missed true edge"),
               Line2D([0], [0], color=COLORS["latent_edge"], lw=2, label="latent -> microbe")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8, frameon=False)
