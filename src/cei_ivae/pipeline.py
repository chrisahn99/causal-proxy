"""
End-to-end pipeline (slide 34): **data -> iVAE -> causal graph -> decoding**.

Everything is driven by one YAML config (see ``configs/``)::

    data:      where the table is, which columns are taxa / auxiliary, preprocessing
    model:     iVAE architecture (IVAEConfig)
    training:  optimisation (TrainConfig)
    causal:    causal-discovery modes and CI test (CausalConfig)
    output:    output directory

Python::

    from cei_ivae.pipeline import PipelineConfig, run_pipeline
    cfg = PipelineConfig.from_yaml("configs/toy.yaml")
    result = run_pipeline(cfg)

Command line::

    python scripts/run_pipeline.py --config configs/toy.yaml

Outputs written to ``output.dir`` (one sub-folder per run)::

    config.yaml           exact config used
    model.pt              trained iVAE (reload with cei_ivae.training.load_model)
    latents.csv           sample_id + z1..zk  (the representation to reuse elsewhere)
    loadings.csv          decoder loadings (features x latents)
    history.csv           training curves
    graph_<mode>.csv      edge list of each causal-discovery mode
    metrics.json          ELBO, MCC and graph metrics (if ground truth is available)
    figures/*.png
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .causal import CausalConfig, DiscoveryResult, discover, latent_footprints, latent_loadings
from .data import DataConfig, PreparedData, load_ground_truth, prepare_data
from .metrics import graph_metrics, mean_corr_coef
from .models import IVAEConfig
from .training import TrainConfig, TrainResult, encode_latents, save_model, train_ivae
from .utils import save_json, save_yaml, load_yaml


def _build(cls, d: Optional[dict]):
    d = dict(d or {})
    known = {f.name for f in fields(cls)}
    unknown = set(d) - known
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**d)


@dataclass
class PipelineConfig:
    """Full configuration of a run (one section per pipeline stage)."""

    data: DataConfig = field(default_factory=DataConfig)
    model: IVAEConfig = field(default_factory=IVAEConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    causal: CausalConfig = field(default_factory=CausalConfig)
    output_dir: str = "outputs"
    run_name: Optional[str] = None

    @classmethod
    def from_dict(cls, d: dict) -> "PipelineConfig":
        out = d.get("output", {}) or {}
        return cls(data=_build(DataConfig, d.get("data")), model=_build(IVAEConfig, d.get("model")),
                   training=_build(TrainConfig, d.get("training")), causal=_build(CausalConfig, d.get("causal")),
                   output_dir=out.get("dir", "outputs"), run_name=out.get("run_name"))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        return cls.from_dict(load_yaml(path))

    def to_dict(self) -> dict:
        return dict(data=asdict(self.data), model=asdict(self.model), training=asdict(self.training),
                    causal=asdict(self.causal), output=dict(dir=self.output_dir, run_name=self.run_name))


@dataclass
class PipelineResult:
    """Everything produced by :func:`run_pipeline`."""

    config: PipelineConfig
    data: PreparedData
    train: TrainResult
    Z: np.ndarray
    latent_names: list
    loadings: pd.DataFrame
    discoveries: Dict[str, DiscoveryResult]
    metrics: dict
    out_dir: Optional[Path] = None


def run_pipeline(cfg: PipelineConfig, df: Optional[pd.DataFrame] = None, save: bool = True,
                 make_figures: bool = True) -> PipelineResult:
    """Run data -> iVAE -> causal discovery -> decoding, and save everything.

    Parameters
    ----------
    cfg : PipelineConfig
    df : DataFrame, optional
        In-memory table (otherwise ``cfg.data.path`` is read).
    save : bool
        Write outputs to ``cfg.output_dir/<run_name>``.
    make_figures : bool
        Also save PNG figures.
    """
    # 0. data ---------------------------------------------------------------------
    data = prepare_data(cfg.data, df=df)
    print(f"[data] {data.summary()}")
    gt = load_ground_truth(cfg.data.ground_truth) if cfg.data.ground_truth else None
    if gt is not None and list(gt.feature_cols) != data.feature_names:
        print("[data] warning: ground-truth features differ from data features (filtering?) -> graph metrics skipped")
        gt_graph_ok = False
    else:
        gt_graph_ok = gt is not None

    # 1. iVAE ---------------------------------------------------------------------
    print(f"[ivae] training (latent_dim={cfg.model.latent_dim}, aux_dim={data.U.shape[1]})")
    tr = train_ivae(data.X, data.U, cfg.model, cfg.training, Z_true=gt.hidden if gt is not None else None)
    Z = encode_latents(tr.model, data.X, data.U)
    latent_names = [f"z{i + 1}" for i in range(Z.shape[1])]
    loadings = latent_loadings(tr.model, Z, data.feature_names, latent_names)
    footprints = latent_footprints(loadings, cfg.causal.footprint_threshold)

    metrics: dict = dict(best_epoch=tr.best_epoch, best_val_neg_elbo=tr.best_val_loss, runtime_s=tr.runtime_s)
    if gt is not None:
        metrics["mcc"] = mean_corr_coef(gt.hidden, Z)
        print(f"[ivae] MCC(true H, Ẑ) = {metrics['mcc']:.3f}")

    # 2. causal discovery ---------------------------------------------------------
    discoveries: Dict[str, DiscoveryResult] = {}
    for mode in cfg.causal.modes:
        res = discover(data.X, data.feature_names, Z, latent_names, mode=mode, config=cfg.causal,
                       footprints=footprints)
        discoveries[mode] = res
        msg = f"[causal] {mode:9s}: {len(res.feature_graph.edges())} microbe-microbe edges"
        if gt_graph_ok:
            gm = graph_metrics(gt.adj_microbes, res.feature_graph.adj, data.feature_names)
            metrics[f"graph_{mode}"] = gm
            msg += (f" | skeleton F1 {gm['skeleton_f1']:.2f}  SHD {gm['shd']}  "
                    f"spurious {len(gm['extra_edges'])}  missed {len(gm['missing_edges'])}")
        print(msg)
    if gt_graph_ok and "augmented" in cfg.causal.modes:  # oracle upper bound: true H instead of Ẑ
        oracle = discover(data.X, data.feature_names, gt.hidden, [f"H{k + 1}" for k in range(gt.hidden.shape[1])],
                          mode="augmented", config=cfg.causal)
        metrics["graph_oracle"] = graph_metrics(gt.adj_microbes, oracle.feature_graph.adj, data.feature_names)
        discoveries["oracle"] = oracle

    result = PipelineResult(cfg, data, tr, Z, latent_names, loadings, discoveries, metrics)
    if save:
        result.out_dir = _save(result, gt, make_figures)
        print(f"[done] outputs in {result.out_dir}")
    return result


def _save(r: PipelineResult, gt, make_figures: bool) -> Path:
    name = r.config.run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    out = Path(r.config.output_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    save_yaml(r.config.to_dict(), out / "config.yaml")
    save_model(r.train.model, out / "model.pt", extra=dict(feature_names=r.data.feature_names,
                                                           aux_names=r.data.aux_names))
    lat = pd.DataFrame(r.Z, columns=r.latent_names)
    lat.insert(0, "sample_id", r.data.sample_ids)
    lat.to_csv(out / "latents.csv", index=False)
    r.loadings.to_csv(out / "loadings.csv")
    pd.DataFrame(r.train.history).to_csv(out / "history.csv", index_label="epoch")
    for mode, res in r.discoveries.items():
        res.graph.to_frame().to_csv(out / f"graph_{mode}.csv", index=False)
    save_json(r.metrics, out / "metrics.json")

    if make_figures:
        import matplotlib
        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
        from . import plotting as P
        fig_dir = out / "figures"
        fig_dir.mkdir(exist_ok=True)
        P.plot_training_history(r.train.history)
        plt.savefig(fig_dir / "training.png", dpi=120); plt.close("all")
        P.plot_loadings(r.loadings, gt.adj_hidden if gt is not None else None)
        plt.savefig(fig_dir / "loadings.png", dpi=120); plt.close("all")
        if gt is not None:
            P.plot_latents_vs_truth(gt.hidden, r.Z)
            plt.savefig(fig_dir / "latents_vs_truth.png", dpi=120); plt.close("all")
        for mode, res in r.discoveries.items():
            # latent mode: the PC graph is over latents only -> draw its mapping onto microbes
            g = res.graph if set(r.data.feature_names) <= set(res.graph.names) else res.feature_graph
            lat = [n for n in g.names if n not in r.data.feature_names]
            true = None
            if gt is not None and list(gt.feature_cols) == r.data.feature_names:
                true = np.zeros((len(g.names), len(g.names)), dtype=int)
                idx = [g.names.index(f) for f in r.data.feature_names]
                true[np.ix_(idx, idx)] = gt.adj_microbes
            fig, ax = plt.subplots(figsize=(6, 6))
            P.plot_graph(g.adj, g.names, true_adj=true, latent_names=lat, ax=ax, title=f"PC - {mode}")
            P.graph_legend(ax)
            plt.savefig(fig_dir / f"graph_{mode}.png", dpi=120, bbox_inches="tight"); plt.close("all")
    return out
