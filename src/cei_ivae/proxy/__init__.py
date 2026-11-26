"""
Learned-confounder-proxy study: *when does conditioning on learned confounder proxies help
structure learning?* (research direction "Option 1"; guide: ``docs/PROXY_STUDY.md``).

generator     synthetic worlds with hidden confounders and a u of chosen causal role
encoders      proxies ẑ (none, oracle, noisy oracle, best linear, PCA, VAE, iVAE) with in-sample,
              cross-fitted and leave-pair-out encoders, plus invariance transforms
citests       CI tests that always condition on the (pair-specific) proxy block: Fisher-z, GCM, KCI
learners      pc_always (custom PC), pc_nodes / fci_nodes / ges_nodes (causal-learn on [ẑ, X])
metrics       ground-truth scores (missed / spurious edges, footprints, R^2(H|ẑ), leakage)
diagnostics   ground-truth-free signals (residual spectrum, copy latents, factorization, u-X, ELBO)
sweep         YAML sweeps, resumable and parallel (scripts/proxy_sweep.py)
analysis      gain over naive, matched comparisons, predictive validity, plots
"""

from .citests import CITester
from .encoders import ProxyProvider, ProxySpec, build_proxy, resolve_k
from .generator import U_ROLES, ProxyDataConfig, ProxyDataset, make_dataset
from .learners import LearnerResult, nodes_learner, orient, pc_always
from .metrics import footprint_metrics, leakage, proxy_metrics, x_graph_metrics
from .sweep import collect, expand_jobs, load_config, run_job, run_sweep

__all__ = ["CITester", "ProxyProvider", "ProxySpec", "build_proxy", "resolve_k", "U_ROLES", "ProxyDataConfig",
           "ProxyDataset", "make_dataset", "LearnerResult", "nodes_learner", "orient", "pc_always",
           "footprint_metrics", "leakage", "proxy_metrics", "x_graph_metrics", "collect", "expand_jobs",
           "load_config", "run_job", "run_sweep"]
