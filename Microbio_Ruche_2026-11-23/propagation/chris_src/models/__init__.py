"""Neural models. Currently: the identifiable VAE (:class:`IVAE`)."""

from .ivae import IVAE, IVAEConfig, MLP

__all__ = ["IVAE", "IVAEConfig", "MLP"]
