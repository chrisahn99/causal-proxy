"""
cei_ivae -- identifiable VAE + causal discovery for gut-microbiome data.

Pipeline (kick-off slide 34)::

    Data (abundances X + auxiliary u)  ->  1. iVAE (latents Ẑ, hidden confounders)
                                       ->  2. causal graph (PC on [X, Ẑ])
                                       ->  3. decoding (latents -> microbes)

Sub-packages / modules
----------------------
data       loading tables, preprocessing (CLR...), auxiliary-variable encoding, toy generator
models     the IVAE model
training   training loop, latent extraction, save / load
causal     PC wrapper, discovery modes, decoding
metrics    MCC, graph metrics
plotting   figures
pipeline   config-driven end-to-end runner
"""

__version__ = "0.1.0"

from .models import IVAE, IVAEConfig  # noqa: E402
from .training import TrainConfig, encode_latents, load_model, save_model, train_ivae  # noqa: E402

__all__ = ["IVAE", "IVAEConfig", "TrainConfig", "train_ivae", "encode_latents", "save_model", "load_model"]
