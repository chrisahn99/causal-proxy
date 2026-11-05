#!/usr/bin/env python
"""Run the full pipeline (data -> iVAE -> PC -> decoding) from a YAML config.

Examples
--------
    python scripts/run_pipeline.py --config configs/toy.yaml
    python scripts/run_pipeline.py --config configs/toy.yaml --set model.latent_dim=2 training.epochs=50
    python scripts/run_pipeline.py --config configs/toy.yaml --run-name toy_sex_only \\
        --set "data.aux=[sex]" data.aux_combine=false

``--set key.sub=value`` overrides any config entry (value parsed as YAML).
"""

import argparse

import yaml

from cei_ivae.pipeline import PipelineConfig, run_pipeline
from cei_ivae.utils import load_yaml


def apply_overrides(cfg: dict, overrides):
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--run-name", default=None, help="sub-folder of output.dir (default: from config / timestamp)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    p.add_argument("--no-figures", action="store_true")
    a = p.parse_args()

    raw = apply_overrides(load_yaml(a.config), a.set)
    if a.run_name:
        raw.setdefault("output", {})["run_name"] = a.run_name
    run_pipeline(PipelineConfig.from_dict(raw), make_figures=not a.no_figures)


if __name__ == "__main__":
    main()
