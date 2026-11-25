"""
The configuration **grid**: which pipeline configurations to run on every dataset.

A grid is a YAML file (see ``configs/grids/``)::

    name: quick
    design: factorial            # factorial | ofat | random:<N>
    design_seed: 0
    seeds: [0]                   # replicate seeds (iVAE init, random strategies)
    aux: [none, all, each, top1:hetero, top1:mi]
    latent_dim: [fixed:2, elbo:1-5, pca:0.8]
    ivae: [base, small]          # names of iVAE hyper-parameter presets
    pc:
      alpha: [0.01, 0.05]
      indep_test: [fisherz]
      use_tiers: [true]
      max_k: [auto]
    ivae_presets:                # optional: add / override presets
      wide: {model: {hidden_dim: 256}, training: {lr: 0.001}}
    probe: {training: {epochs: 80}}   # small iVAE used by elbo-/active-based strategies
    save_latents: false

Designs
-------
``factorial``  every combination of every axis (can be large!)
``ofat``       one-factor-at-a-time around the baseline (= the first value of
               every axis): cheap sensitivity analysis
``random:N``   N configurations sampled uniformly from the factorial design
               (seeded by ``design_seed``)

Each expanded configuration gets a **run id**: a hash of the dataset id, the
strategy strings, the *content* of the iVAE preset and probe settings, and the
PC parameters. Same inputs -> same id -> the run is skipped if it already
exists, which makes the whole pipeline resumable and idempotent.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

import numpy as np

from ..utils import load_yaml
from .strategies import validate_aux_strategy, validate_latent_strategy

#: Built-in iVAE hyper-parameter presets ({model: IVAEConfig fields, training: TrainConfig fields}).
BUILTIN_PRESETS: Dict[str, dict] = {
    "base": {"model": {"hidden_dim": 64, "n_layers": 3, "activation": "xtanh", "prior_mean": "zero",
                       "decoder_var": "learn"},
             "training": {"epochs": 300, "batch_size": 128, "lr": 0.003, "early_stopping_patience": 30,
                          "lr_patience": 10, "val_fraction": 0.1}},
    "small": {"model": {"hidden_dim": 32, "n_layers": 2},
              "training": {"epochs": 300, "lr": 0.003, "early_stopping_patience": 30}},
    "large": {"model": {"hidden_dim": 128, "n_layers": 4},
              "training": {"epochs": 300, "lr": 0.001, "early_stopping_patience": 30}},
    "beta2": {"model": {}, "training": {"epochs": 300, "lr": 0.003, "beta": 2.0, "early_stopping_patience": 30}},
    "fixedvar": {"model": {"decoder_var": 0.1}, "training": {"epochs": 300, "lr": 0.003, "early_stopping_patience": 30}},
    "meanprior": {"model": {"prior_mean": "learn"}, "training": {"epochs": 300, "lr": 0.003, "early_stopping_patience": 30}},
    "fast": {"model": {"hidden_dim": 32, "n_layers": 2},
             "training": {"epochs": 120, "lr": 0.005, "early_stopping_patience": 15}},
}

DEFAULT_PROBE = {"model": {"hidden_dim": 32, "n_layers": 2},
                 "training": {"epochs": 80, "lr": 0.005, "early_stopping_patience": 15}}

AXES = ("aux", "latent_dim", "ivae", "alpha", "indep_test", "use_tiers", "max_k", "u_node", "seed")


def _as_list(v) -> list:
    return list(v) if isinstance(v, (list, tuple)) else [v]


@dataclass
class GridSpec:
    """Parsed grid file. See the module docstring for the YAML format."""

    name: str = "grid"
    design: str = "factorial"
    design_seed: int = 0
    seeds: List[int] = field(default_factory=lambda: [0])
    aux: List[str] = field(default_factory=lambda: ["all"])
    latent_dim: List[str] = field(default_factory=lambda: ["fixed:2"])
    ivae: List[str] = field(default_factory=lambda: ["base"])
    alpha: List[float] = field(default_factory=lambda: [0.01])
    indep_test: List[str] = field(default_factory=lambda: ["fisherz"])
    use_tiers: List[bool] = field(default_factory=lambda: [True])
    max_k: List[Any] = field(default_factory=lambda: ["auto"])
    u_node: List[bool] = field(default_factory=lambda: [False])   # u as a PC context node (CD-NOD style)
    ivae_presets: Dict[str, dict] = field(default_factory=dict)
    probe: dict = field(default_factory=lambda: copy.deepcopy(DEFAULT_PROBE))
    save_latents: bool = False

    @classmethod
    def from_dict(cls, d: dict) -> "GridSpec":
        d = dict(d)
        pc = d.pop("pc", {}) or {}
        g = cls(
            name=d.pop("name", "grid"), design=str(d.pop("design", "factorial")),
            design_seed=int(d.pop("design_seed", 0)), seeds=[int(s) for s in _as_list(d.pop("seeds", [0]))],
            aux=[str(a) for a in _as_list(d.pop("aux", ["all"]))],
            latent_dim=[str(x) if not isinstance(x, int) else f"fixed:{x}" for x in _as_list(d.pop("latent_dim", ["fixed:2"]))],
            ivae=[str(x) for x in _as_list(d.pop("ivae", ["base"]))],
            alpha=[float(a) for a in _as_list(pc.pop("alpha", [0.01]))],
            indep_test=[str(t) for t in _as_list(pc.pop("indep_test", ["fisherz"]))],
            use_tiers=[bool(t) for t in _as_list(pc.pop("use_tiers", [True]))],
            max_k=_as_list(pc.pop("max_k", ["auto"])),
            u_node=[bool(t) for t in _as_list(pc.pop("u_node", [False]))],
            ivae_presets=d.pop("ivae_presets", {}) or {},
            probe=d.pop("probe", None) or copy.deepcopy(DEFAULT_PROBE),
            save_latents=bool(d.pop("save_latents", False)),
        )
        if d or pc:
            raise ValueError(f"Unknown grid keys: {sorted(set(d) | {'pc.' + k for k in pc})}")
        g.validate()
        return g

    @classmethod
    def from_yaml(cls, path) -> "GridSpec":
        return cls.from_dict(load_yaml(path))

    # -- helpers ------------------------------------------------------------------
    def presets(self) -> Dict[str, dict]:
        return {**BUILTIN_PRESETS, **self.ivae_presets}

    def validate(self) -> None:
        for a in self.aux:
            if a != "each":
                validate_aux_strategy(a)
        for s in self.latent_dim:
            validate_latent_strategy(s)
        unknown = [p for p in self.ivae if p not in self.presets()]
        if unknown:
            raise ValueError(f"Unknown iVAE presets {unknown}; available: {sorted(self.presets())}")
        if not (self.design in ("factorial", "ofat") or self.design.startswith("random:")):
            raise ValueError(f"Unknown design '{self.design}'")

    def to_dict(self) -> dict:
        return asdict(self)

    def axes(self, aux_values: List[str]) -> Dict[str, list]:
        """Value lists of every axis (with ``aux`` already expanded for a dataset)."""
        return dict(aux=aux_values, latent_dim=self.latent_dim, ivae=self.ivae, alpha=self.alpha,
                    indep_test=self.indep_test, use_tiers=self.use_tiers, max_k=self.max_k, u_node=self.u_node,
                    seed=self.seeds)


@dataclass(frozen=True)
class RunSpec:
    """One configuration of the pipeline, before resolution on the data."""

    aux: str
    latent_dim: str
    ivae: str
    alpha: float
    indep_test: str
    use_tiers: bool
    max_k: Any
    seed: int
    u_node: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def design_points(grid: GridSpec, aux_values: List[str]) -> List[RunSpec]:
    """Expand the grid into concrete :class:`RunSpec` s for one dataset."""
    axes = grid.axes(aux_values)
    if any(len(v) == 0 for v in axes.values()):
        return []
    if grid.design == "ofat":
        base = {k: v[0] for k, v in axes.items()}
        pts = [base]
        for k, vals in axes.items():
            for v in vals[1:]:
                pts.append({**base, k: v})
    else:
        pts = [dict(zip(axes, combo)) for combo in itertools.product(*axes.values())]
        if grid.design.startswith("random:"):
            n = int(grid.design.split(":")[1])
            rng = np.random.default_rng(grid.design_seed)
            if n < len(pts):
                pts = [pts[i] for i in sorted(rng.choice(len(pts), size=n, replace=False))]
    seen, out = set(), []
    for p in pts:
        if p.get("aux") == "none":                      # no u -> no context node to add
            p = {**p, "u_node": False}
        rs = RunSpec(**p)
        if rs not in seen:
            seen.add(rs)
            out.append(rs)
    return out


def run_id(dataset_id: str, rs: RunSpec, grid: GridSpec) -> str:
    """Deterministic 12-hex id of a (dataset, configuration) pair."""
    spec = rs.to_dict()
    if not spec.get("u_node"):                          # default: ids identical to those of older grids
        spec.pop("u_node", None)
    payload = dict(dataset=dataset_id, spec=spec, preset=grid.presets()[rs.ivae],
                   probe=grid.probe if (rs.latent_dim.startswith(("elbo", "active")) or rs.aux.endswith(":elbo")) else None)
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:12]
