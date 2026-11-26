"""
Generic synthetic SCMs with masked nodes, for the failure-mode study of iVAE-based causal discovery.

graphs    random DAGs, masking strategies, latent projection (ADMG) and MAG skeleton
scm       :class:`SCMConfig`, :func:`generate` (mechanisms, noise, environments), :func:`describe`
evaluate  ground truth and scores of estimated graphs / latents, reference baselines, corpus evaluation
"""

from .graphs import choose_hidden, hidden_reach, latent_projection, mag_skeleton, random_dag
from .scm import ENV_STRENGTHS, MECHANISMS, NOISES, SCMConfig, SyntheticDataset, describe, generate

__all__ = ["SCMConfig", "SyntheticDataset", "generate", "describe", "random_dag", "choose_hidden",
           "hidden_reach", "latent_projection", "mag_skeleton", "MECHANISMS", "NOISES", "ENV_STRENGTHS"]
