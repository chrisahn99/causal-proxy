"""
Linear-Gaussian worlds with *known parameters*: population covariance in closed form, any number of fresh samples.

The sweep generator (:mod:`cei_ivae.synthetic.scm`) standardises with sample moments and keeps no weights, so it cannot
say whether a wrong decision comes from a wrong **population target** (the partial correlation given ẑ is not zero) or
from a badly **calibrated test** (it is zero, but the null distribution is off). This one can. Same recipe: root
confounders, ``children`` observed children each, a sparse X-X DAG, weights ±U(0.5, 2) rescaled so that the parents
explain ``1 - noise_frac`` of each variable. All variables have unit population variance; u plays no role.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from ..synthetic.graphs import random_dag, topological_order


@dataclass
class LinearWorld:
    dag: np.ndarray        # (d, d) X-X DAG
    children: np.ndarray   # (q, d) 0/1
    M: np.ndarray          # (d + q, d + q): [X, H] = M' eps

    @property
    def d(self) -> int:
        return len(self.dag)

    @property
    def q(self) -> int:
        return len(self.children)

    @property
    def cov(self) -> np.ndarray:
        """Population covariance of [X, H]."""
        return self.M.T @ self.M

    @property
    def truth(self) -> SimpleNamespace:
        """The fields the scoring functions need."""
        sk = (self.dag + self.dag.T) > 0
        sh = (self.children.T @ self.children) > 0
        np.fill_diagonal(sh, False)
        return SimpleNamespace(D=self.dag, names=[f"X{i + 1}" for i in range(self.d)], hidden_children=self.children,
                               confounded=(sh & ~sk).astype(int))

    def sample(self, n: int, rng: np.random.Generator):
        V = rng.standard_normal((n, self.d + self.q)) @ self.M
        return V[:, :self.d], V[:, self.d:]


def linear_world(d: int = 30, q: int = 3, children: int = 10, degree: float = 2.0, noise_frac: float = 0.5,
                 seed: int = 0) -> LinearWorld:
    rng = np.random.default_rng([seed, 271828])
    dag = random_dag(d, degree, "er", rng) if degree > 0 else np.zeros((d, d), int)
    ch = np.zeros((q, d), int)
    for k in range(q):
        ch[k, rng.choice(d, min(children, d), replace=False)] = 1
    M = np.zeros((d + q, d + q))                       # column j: coefficients of node j on the innovations
    M[range(d, d + q), range(d, d + q)] = 1.0
    for j in topological_order(dag):
        pa = np.r_[np.flatnonzero(dag[:, j]), d + np.flatnonzero(ch[:, j])]
        if len(pa) == 0:
            M[j, j] = 1.0
            continue
        f = M[:, pa] @ (rng.uniform(0.5, 2.0, len(pa)) * rng.choice([-1, 1], len(pa)))
        M[:, j] = np.sqrt(1 - noise_frac) * f / np.linalg.norm(f)
        M[j, j] += np.sqrt(noise_frac)
    return LinearWorld(dag, ch, M)


def pure_child_world(c: int, seed: int = 0) -> LinearWorld:
    """One confounder, ``c`` children at unit signal-to-noise, no X-X edge: every pair is a null given H. The exact
    posterior mean gives partial correlation -1/(c-1) (full input) and +1/c (pair withheld), up to loading signs."""
    return linear_world(c, 1, c, 0.0, 0.5, seed)
