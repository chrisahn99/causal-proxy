"""Paired, known-latent experiments with analytic population covariance."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import ndtri
from scipy.stats import rankdata

from chris_src.synthetic.graphs import random_dag
from records import partial_corr, recovery, true_cpdag


def design(family, rng):
    d = 8 if family == "branch8" else 3
    w = np.zeros((d, d))
    w[0, 1] = 1.0
    if family == "collider3":
        w[2, 1] = 1.0
    else:
        w[1, 2] = 1.0
    if family == "branch8":
        side = random_dag(5, 1.5, "er", rng)
        weights = rng.choice([-1, 1], size=(5, 5)) * rng.uniform(.7, 1.2, size=(5, 5))
        w[3:, 3:] = side * weights
        # Grow branches out of Z1. The focal Z1 -> Z2 -> Z3 paths and
        # Z1 _||_ Z3 | Z2 are preserved whatever the random side graph.
        w[0, np.flatnonzero(side.sum(axis=0) == 0) + 3] = .75
    return w


def cases(pilot):
    if pilot:
        return [("oracle", 0.), ("noise_middle", .25), ("noise_endpoint", .25)]
    noisy = [(kind, level) for kind in ("noise_middle", "noise_endpoint")
             for level in (.0625, .25, 1.)]
    return [("oracle", 0.), *noisy, ("affine_middle", 0.), ("cubic_middle", .4),
            ("rotation", 20.)]


def distort(z, cov, eta, kind, level):
    """Return proxy observations, their covariance and Cov(Z, proxy)."""
    out = z.copy()
    cov_proxy, cross = cov.copy(), cov.copy()
    sd = np.sqrt(np.diag(cov))
    if kind.startswith("noise_"):
        j = 1 if kind == "noise_middle" else 2
        variance = level * cov[j, j]
        out[:, j] += np.sqrt(variance) * eta
        cov_proxy[j, j] += variance
    elif kind == "cubic_middle":
        j = 1
        standard = z[:, j] / sd[j]
        out[:, j] += sd[j] * level * standard**3
        factor = 1 + 3 * level
        cross[:, j] *= factor
        cov_proxy[j, :] *= factor
        cov_proxy[:, j] *= factor
        cov_proxy[j, j] = cov[j, j] * (1 + 6 * level + 15 * level**2)
    elif kind in ("affine_middle", "rotation"):
        transform = np.eye(z.shape[1])
        if kind == "affine_middle":
            transform[1, 1] = -2.5
        else:
            angle = np.deg2rad(level)
            transform[1:3, 1:3] = [[np.cos(angle), np.sin(angle)],
                                    [-np.sin(angle), np.cos(angle)]]
            transform = transform * sd[None, :] / sd[:, None]
        out = z @ transform
        if kind == "affine_middle":
            out[:, 1] += 1.7
        cross = cov @ transform
        cov_proxy = transform.T @ cross
    elif kind != "oracle":
        raise ValueError(kind)
    return out, cov_proxy, cross


def run_controlled(records, seed, family, pilot):
    family_number = ("chain3", "collider3", "branch8").index(family)
    streams = np.random.SeedSequence([20261123, seed, family_number]).spawn(3)
    base = design(family, np.random.default_rng(streams[0]))
    d = len(base)
    names = [f"Z{i + 1}" for i in range(d)]
    innovations = np.random.default_rng(streams[1]).standard_normal((2000, d))
    eta = np.random.default_rng(streams[2]).standard_normal(2000)
    np.savez_compressed(records.folder / "draws.npz", innovations=innovations, error=eta)
    dag = (base != 0).astype(int)
    cpdag = true_cpdag(dag, names)
    probes = [("endpoints_marginal", 0, 2, []), ("endpoints_given_middle", 0, 2, [1])]
    for effect in ([1.] if pilot else [.4, 1.]):
        weights = effect * base
        mixing = np.linalg.inv(np.eye(d) - weights)
        z = innovations @ mixing
        cov = mixing.T @ mixing
        world_id = f"{family}_s{seed}_w{effect:g}"
        records.world(world_id, family=family, seed=seed, effect=effect, names=names,
                      weight_matrix=weights, target_dag=dag, target_cpdag_endpoints=cpdag,
                      reference="latent_cpdag", true_covariance=cov,
                      middle_role="collider" if family == "collider3" else "mediator",
                      endpoint_role="source" if family == "collider3" else "leaf")
        for kind, level in cases(pilot):
            values, cov_proxy, cross = distort(z, cov, eta, kind, level)
            sd_cross = np.sqrt(np.outer(np.diag(cov), np.diag(cov_proxy)))
            cc = np.abs(cross / sd_cross)
            rows, cols = linear_sum_assignment(-cc)
            for n in (100, 500, 2000):
                repr_id = f"{world_id}__n{n}__{kind}_{level:g}"
                records.representation(repr_id, world_id, n=n, kind=kind, level=level,
                         covariance_population=cov_proxy, abs_cross_corr_population=cc,
                         mcc_population=float(cc[rows, cols].mean()),
                         rho_endpoints_conditional_population_raw=partial_corr(cov_proxy, 0, 2, [1]),
                         recovery_on_rows=recovery(z[:n], values[:n]))
                scales = {"raw": values[:n]}
                if not pilot and kind in ("oracle", "cubic_middle"):
                    scales["rank_gaussian"] = ndtri((rankdata(values[:n], axis=0) - .5) / n)
                for scale, data in scales.items():
                    for alpha in ([.05] if pilot else [.01, .05]):
                        records.graph(repr_id, data, names, alpha, scale, d, probes)
