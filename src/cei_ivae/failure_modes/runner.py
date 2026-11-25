"""
Grid runner: datasets x configurations -> causal graphs on disk.

For every dataset and every configuration of the grid:

1. **resolve** the strategies on the data (which columns are ``u``, which latent
   dimension ``k``, which PC conditioning cap) -- deterministic given the seed;
2. **train** the iVAE (cached: configurations that only differ in PC parameters,
   or whose strategies resolve to the same ``u`` / ``k``, share one model);
3. run **PC on [observed variables, latents]** with latents placed in an earlier
   tier than the observed variables (``use_tiers``);
4. **save** the graph + metadata in ``graphs/<dataset_id>/<run_id>/`` and append
   a ledger row. Failures are recorded too (``status: failed``) -- they are data
   for the failure-mode analysis.

Runs whose id already exists with ``status: ok`` are skipped, so the same
command can be re-launched after an interruption, or with an enlarged grid,
and only the missing graphs are computed.
"""

from __future__ import annotations

import hashlib
import os
import json
import platform
import time
import traceback
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from .. import __version__
from ..causal import CausalConfig, discover
from ..data.auxiliary import encode_auxiliary
from ..models import IVAEConfig
from ..models.ivae import gaussian_kl
from ..training import TrainConfig, encode_latents, train_ivae
from .datasets import DatasetSpec, LoadedDataset, file_sha256, load_dataset
from .grid import BUILTIN_PRESETS, GridSpec, RunSpec, design_points, run_id
from .store import CorpusStore, graph_summary
from .strategies import (ScoreBook, candidate_labels, expand_aux_strategies, resolve_aux,
                         resolve_latent_dim, resolve_max_k)


# ----------------------------------------------------------------------------
# Config helpers
# ----------------------------------------------------------------------------
def build_configs(preset: dict, latent_dim: int, seed: int) -> Tuple[IVAEConfig, TrainConfig]:
    """Preset (merged on top of ``base``) -> concrete model / training configs."""
    base = BUILTIN_PRESETS["base"]
    model = {**base["model"], **preset.get("model", {}), "latent_dim": int(latent_dim)}
    train = {**base["training"], **preset.get("training", {}), "seed": int(seed), "log_every": 0}
    return IVAEConfig(**model), TrainConfig(**train)


def per_unit_kl(model, X: np.ndarray, U: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Average KL(q(z|x,u) || p(z|u)) of each latent unit on rows ``idx``."""
    with torch.no_grad():
        x = torch.tensor(X[idx], dtype=torch.float32)
        u = torch.tensor(U[idx], dtype=torch.float32)
        mq, vq = model.encoder_params(x, u)
        mp, vp = model.prior_params(u)
        return gaussian_kl(mq, vq, mp, vp).mean(0).numpy()


def _portable(path: Optional[str]) -> Optional[str]:
    """Path relative to the working directory when possible (portable metadata)."""
    if not path:
        return path
    try:
        return os.path.relpath(path)
    except ValueError:
        return path


def _software() -> dict:
    import causallearn  # noqa: F401
    from importlib.metadata import version
    return dict(cei_ivae=__version__, torch=torch.__version__, causal_learn=version("causal-learn"),
                numpy=np.__version__, python=platform.python_version())


# ----------------------------------------------------------------------------
# Per-dataset context with caches
# ----------------------------------------------------------------------------
class DatasetContext:
    """Holds a loaded dataset and caches everything reusable across runs."""

    def __init__(self, ds: LoadedDataset, grid: GridSpec):
        self.ds, self.grid = ds, grid
        self._U: Dict[Tuple[str, ...], Tuple[np.ndarray, List[str]]] = {}
        self._probe: Dict[tuple, Tuple[float, np.ndarray]] = {}
        self._ivae: Dict[tuple, dict] = {}
        self.book = ScoreBook(ds, elbo_fn=lambda cols: self.probe(tuple(cols), self._probe_k(), seed=0)[0])

    # -- u ------------------------------------------------------------------------
    def aux_specs(self, cols) -> List[dict]:
        out = []
        for c in cols:
            if self.ds.aux_types[c] == "continuous" and self.ds.spec.continuous_aux.startswith("bins"):
                out.append({"column": c, "type": "continuous", "bins": int(self.ds.spec.continuous_aux[4:])})
            else:
                out.append({"column": c, "type": self.ds.aux_types[c]})
        return out

    def U(self, cols: Tuple[str, ...]) -> Tuple[np.ndarray, List[str]]:
        if cols not in self._U:
            self._U[cols] = encode_auxiliary(self.ds.frame, self.aux_specs(cols))
        return self._U[cols]

    def aux_diagnostics(self, cols) -> dict:
        if not cols:
            return dict(n_segments=1, min_segment_size=len(self.ds.X))
        seg = pd.Series(["|".join(map(str, t)) for t in zip(*[candidate_labels(self.ds, c) for c in cols])])
        counts = seg.value_counts()
        return dict(n_segments=int(len(counts)), min_segment_size=int(counts.min()))

    # -- probes (small iVAEs used by elbo / active strategies) ----------------------
    def _probe_k(self) -> int:
        return int(min(self.grid.probe.get("latent_dim", 2), self.ds.X.shape[1] - 1))

    def probe(self, cols: Tuple[str, ...], k: int, seed: int) -> Tuple[float, np.ndarray]:
        """Train (cached) a probe iVAE -> (held-out -ELBO, per-unit KL)."""
        key = (cols, k, seed)
        if key not in self._probe:
            preset = {kk: v for kk, v in self.grid.probe.items() if kk in ("model", "training")}
            mc, tc = build_configs(preset, k, seed)
            U, _ = self.U(cols)
            r = train_ivae(self.ds.X, U, mc, tc)
            idx = r.val_idx if len(r.val_idx) else np.arange(len(self.ds.X))
            self._probe[key] = (r.best_val_loss, per_unit_kl(r.model, self.ds.X, U, idx))
        return self._probe[key]

    # -- full iVAE -------------------------------------------------------------------
    def ivae(self, cols: Tuple[str, ...], k: int, preset_name: str, seed: int) -> dict:
        """Train (or reuse) the iVAE of a configuration. ``cache_hit`` tells whether it was reused."""
        key = (cols, k, preset_name, seed)
        if key in self._ivae:
            return {**self._ivae[key], "cache_hit": True}
        if key not in self._ivae:
            mc, tc = build_configs(self.grid.presets()[preset_name], k, seed)
            U, _ = self.U(cols)
            t0 = time.time()
            r = train_ivae(self.ds.X, U, mc, tc)
            Z = encode_latents(r.model, self.ds.X, U)
            idx = r.val_idx if len(r.val_idx) else np.arange(len(self.ds.X))
            kl = per_unit_kl(r.model, self.ds.X, U, idx)
            C = np.corrcoef(Z, rowvar=False) if k > 1 else np.ones((1, 1))
            diag = dict(
                best_val_neg_elbo=r.best_val_loss, best_epoch=r.best_epoch, epochs_run=len(r.history["train_loss"]),
                final_train_neg_elbo=float(r.history["train_loss"][-1]),
                kl_per_unit=kl.round(4).tolist(), active_units=int((kl > 0.05).sum()),
                latent_std=Z.std(0).round(4).tolist(),
                max_abs_latent_corr=float(np.abs(C[np.triu_indices(k, 1)]).max()) if k > 1 else 0.0,
            )
            self._ivae[key] = dict(Z=Z, diag=diag, model_cfg=mc.to_dict(), train_cfg=tc.to_dict(),
                                   train_s=time.time() - t0)
        return {**self._ivae[key], "cache_hit": False}


# ----------------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------------
def execute_run(ctx: DatasetContext, rs: RunSpec, rid: str, store: CorpusStore, grid_info: dict,
                dataset_meta: dict, software: dict) -> dict:
    ds = ctx.ds
    meta = dict(run_id=rid, status="running", created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                grid=grid_info, dataset=dataset_meta, config=rs.to_dict(), software=software)
    t0 = time.time()
    try:
        cols, aux_details = resolve_aux(rs.aux, ctx.book, rs.seed)
        cols = tuple(cols)
        U, aux_names = ctx.U(cols)
        k, k_details = resolve_latent_dim(
            rs.latent_dim, ds.X,
            probe_elbo=lambda kk: ctx.probe(cols, kk, rs.seed)[0],
            probe_active=lambda kmax: ctx.probe(cols, kmax, rs.seed)[1])
        latent_names = [f"z{i + 1}" for i in range(k)]
        while set(latent_names) & set(ds.observed):           # avoid clashes with column names
            latent_names = ["_" + n for n in latent_names]
        max_k = resolve_max_k(rs.max_k, len(ds.observed) + k)
        meta["resolved"] = dict(aux_columns=list(cols), aux_encoded=aux_names, aux_dim=int(U.shape[1]),
                                aux_details=aux_details, latent_dim=k, latent_details=k_details,
                                latent_names=latent_names, max_k=max_k)
        t_resolve = time.time() - t0

        fit = ctx.ivae(cols, k, rs.ivae, rs.seed)
        meta["resolved"].update(ivae_model=fit["model_cfg"], ivae_training=fit["train_cfg"])
        meta["diagnostics"] = dict(ivae={**fit["diag"], "cache_hit": fit["cache_hit"]}, aux=ctx.aux_diagnostics(cols))

        t1 = time.time()
        context, context_names = None, []
        if getattr(rs, "u_node", False) and cols:      # u as one segment-index node (CD-NOD style)
            seg = pd.Series(["|".join(map(str, t)) for t in zip(*[candidate_labels(ds, c) for c in cols])])
            context, context_names = seg.factorize()[0].astype(float)[:, None], ["u"]
            while set(context_names) & (set(ds.observed) | set(latent_names)):
                context_names = ["_" + n for n in context_names]
            meta["resolved"]["max_k"] = max_k = resolve_max_k(rs.max_k, len(ds.observed) + k + 1)
        res = discover(ds.X, ds.observed, fit["Z"], latent_names, mode="augmented",
                       config=CausalConfig(alpha=rs.alpha, indep_test=rs.indep_test, use_tiers=rs.use_tiers,
                                           max_k=max_k, seed=rs.seed),
                       context=context, context_names=context_names)
        pc_s = time.time() - t1
        kinds = {**{n: "observed" for n in ds.observed}, **{n: "latent" for n in latent_names},
                 **{n: "context" for n in context_names}}
        meta["graph"] = graph_summary(res.graph, kinds)
        meta["diagnostics"]["pc"] = dict(n_nodes=len(res.graph.names))
        # train_s = cost of fitting this configuration's iVAE (even if reused from the cache)
        meta["timing"] = dict(resolve_s=t_resolve, train_s=fit["train_s"], pc_s=pc_s, total_s=time.time() - t0)
        meta["status"] = "ok"
        store.save_run(ds.dataset_id, rid, meta, res.graph, kinds,
                       latents=fit["Z"] if ctx.grid.save_latents else None)
    except Exception as e:  # a failure is a result too
        meta.update(status="failed", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
        meta.setdefault("timing", {})["total_s"] = time.time() - t0
        store.save_run(ds.dataset_id, rid, meta)
    return meta


# ----------------------------------------------------------------------------
# Whole grid
# ----------------------------------------------------------------------------
def plan_dataset(ds: LoadedDataset, grid: GridSpec) -> List[Tuple[RunSpec, str]]:
    """All (RunSpec, run_id) pairs of a dataset, before skipping / sharding."""
    aux_values = expand_aux_strategies(grid.aux, ds.aux_candidates)
    return [(rs, run_id(ds.dataset_id, rs, grid)) for rs in design_points(grid, aux_values)]


def dataset_card(ds: LoadedDataset, book: Optional[ScoreBook] = None) -> dict:
    """Metadata written once per dataset (``datasets/<id>.json``)."""
    gt = None
    if ds.spec.ground_truth:
        gt = dict(path=_portable(ds.spec.ground_truth), sha256=file_sha256(ds.spec.ground_truth))
    card = dict(dataset_id=ds.dataset_id, name=ds.name, path=_portable(ds.spec.path), sha256=ds.sha256,
                roles_source=ds.roles_source, observed=ds.observed, aux_candidates=ds.aux_candidates,
                aux_types=ds.aux_types, spec=ds.spec.to_dict(), descriptors=ds.descriptors,
                ground_truth=gt, notes=ds.spec.notes)
    if book is not None and ds.aux_candidates:
        card["aux_candidate_scores"] = book.table()
    return card


def run_grid(specs: List[DatasetSpec], grid: GridSpec, root: str, force: bool = False, dry_run: bool = False,
             max_runs: Optional[int] = None, shard: Tuple[int, int] = (0, 1), verbose: bool = True) -> pd.DataFrame:
    """Run ``grid`` on every dataset of ``specs`` and populate the corpus at ``root``.

    Parameters
    ----------
    specs : list of DatasetSpec
    grid : GridSpec
    root : str
        Corpus directory (created if needed).
    force : bool
        Recompute runs that already exist.
    dry_run : bool
        Only print / return the plan.
    max_runs : int, optional
        Stop after this many *new* runs (budget).
    shard : (i, n)
        Only process runs whose id falls in shard ``i`` of ``n`` (for parallel /
        cluster jobs: launch n processes with i = 0..n-1).

    Returns
    -------
    DataFrame with one row per planned run (status ``planned`` / ``skipped`` / ``ok`` / ``failed``).
    """
    store = None if dry_run else CorpusStore(root)
    grid_dict = grid.to_dict()
    digest = hashlib.sha1(json.dumps(grid_dict, sort_keys=True, default=str).encode()).hexdigest()[:8]
    grid_info = dict(name=grid.name, hash=digest, design=grid.design)
    if store:
        store.save_grid(grid_dict, grid.name, digest)
    software = _software()
    rows, n_new = [], 0

    for spec in specs:
        try:
            ds = load_dataset(spec)
        except Exception as e:
            print(f"[skip dataset] {spec.path}: {type(e).__name__}: {e}")
            rows.append(dict(dataset_id=spec.path, status="dataset_error", error=str(e)))
            continue
        plan = [(rs, rid) for rs, rid in plan_dataset(ds, grid) if int(rid, 16) % shard[1] == shard[0]]
        todo = [(rs, rid) for rs, rid in plan if force or dry_run or not store.is_done(ds.dataset_id, rid)]
        if verbose:
            print(f"[{ds.dataset_id}] n={len(ds.X)} p={len(ds.observed)} | roles: {ds.roles_source} | "
                  f"u-candidates: {ds.aux_candidates or '-'} | {len(plan)} configs, {len(todo)} to run")
        if dry_run:
            rows += [dict(dataset_id=ds.dataset_id, run_id=rid, status="planned", **rs.to_dict()) for rs, rid in plan]
            continue
        rows += [dict(dataset_id=ds.dataset_id, run_id=rid, status="skipped", **rs.to_dict())
                 for rs, rid in plan if (rs, rid) not in todo]
        if not todo:
            continue
        ctx = DatasetContext(ds, grid)
        store.save_dataset_card(ds.dataset_id, dataset_card(ds, ctx.book))
        dataset_meta = dict(id=ds.dataset_id, name=ds.name, path=_portable(ds.spec.path), sha256=ds.sha256,
                            n_samples=int(len(ds.X)), n_observed=len(ds.observed),
                            ground_truth=_portable(ds.spec.ground_truth))
        for i, (rs, rid) in enumerate(todo, 1):
            if max_runs is not None and n_new >= max_runs:
                break
            meta = execute_run(ctx, rs, rid, store, grid_info, dataset_meta, software)
            n_new += 1
            res, g = meta.get("resolved", {}), meta.get("graph", {})
            rows.append(dict(dataset_id=ds.dataset_id, run_id=rid, status=meta["status"], **rs.to_dict(),
                             aux_columns="+".join(res.get("aux_columns", [])), k=res.get("latent_dim"),
                             n_edges_observed=g.get("n_edges_observed")))
            if verbose:
                tag = (f"u={'+'.join(res.get('aux_columns', [])) or '-'} k={res.get('latent_dim')} "
                       f"edges(obs)={g.get('n_edges_observed')}") if meta["status"] == "ok" else meta.get("error")
                print(f"  [{i}/{len(todo)}] {rid} {meta['status']:6s} aux={rs.aux} dim={rs.latent_dim} "
                      f"ivae={rs.ivae} alpha={rs.alpha} seed={rs.seed} -> {tag}")
        if max_runs is not None and n_new >= max_runs:
            print(f"[budget] stopped after {n_new} new runs")
            break
    return pd.DataFrame(rows)
