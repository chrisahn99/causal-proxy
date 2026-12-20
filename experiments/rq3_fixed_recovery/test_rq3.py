"""Run from this directory with python -m unittest -v."""
import unittest
from itertools import combinations

import numpy as np
from pc import (basis, center, correlations, cutoff, distance, gram, probe, r2, rotate,
                score, skeleton, vote)
from study import design, fresh_plan
from coupling import coupled
from fixed import exact_path
from summarize import bootstrap, validate
from twin import second_view


class Tests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.x, self.h, _, self.b, self.l = design.sample(fresh_plan()[0], 20, 20, 300)
        self.x, self.h = self.x[-300:], self.h[-300:]
        self.z = self.x[:, :3] + self.rng.normal(size=(300, 3))

    def test_external_projection(self):
        q = basis(center(self.z))
        x = center(self.x)
        r = x - q @ (q.T @ x)
        np.testing.assert_allclose(gram(x, self.z), r.T @ r, atol=1e-10)
        np.testing.assert_allclose(gram(x, self.z, weight=.5), (gram(x) + r.T @ r) / 2)
        np.testing.assert_allclose(gram(x, self.z, np.zeros_like(self.z)), r.T @ r, atol=1e-10)

    def test_partial_correlations(self):
        rho = correlations(gram(self.x, self.z))
        for size in range(4):
            for s in combinations(range(2, 8), size):
                controls = np.c_[np.ones(300), self.z, self.x[:, s]]
                x = self.x[:, :2]
                res = x - controls @ np.linalg.lstsq(controls, x, rcond=None)[0]
                self.assertAlmostEqual(rho(s)[0, 1], np.corrcoef(res.T)[0, 1], places=11)

    def test_rotation_joint_moments_and_probe(self):
        joint = np.c_[self.z, self.x[:, 3:6], self.z]
        new, err = rotate(self.h, joint, self.rng)
        self.assertLess(err, 1e-10)
        self.assertGreater(np.linalg.norm(joint - new), 1.)
        np.testing.assert_allclose(new[:, :3], new[:, -3:], atol=1e-10)
        coef = probe(self.z[:80], self.h[:80])
        np.testing.assert_allclose(r2(new[:, :3], self.h, coef), r2(self.z, self.h, coef), atol=1e-11)

    def test_affine_invariance(self):
        z2 = self.z @ np.array([[2, 0, .7], [.3, -1, 0], [1, 0, 1]]) + 8
        self.assertEqual(skeleton(gram(self.x, self.z), 300), skeleton(gram(self.x, z2), 300))

    def test_exact_residual_path(self):
        d = np.c_[np.ones(300), self.h]
        q = basis(d)
        cross = self.x.T @ (self.z - q @ (q.T @ self.z))
        for t, z, err in exact_path(self.x, self.h, self.z, self.rng):
            self.assertLess(err, 1e-10)
            np.testing.assert_allclose(z.T @ z, self.z.T @ self.z, atol=1e-10)
            np.testing.assert_allclose(self.x.T @ (z - q @ (q.T @ z)), t * cross, atol=1e-10)

    def test_scm_and_endpoints(self):
        x2 = second_view(self.h, self.b, self.l, np.random.default_rng(5))
        eps = np.random.default_rng(5).normal(size=self.x.shape)
        np.testing.assert_allclose(x2 @ (np.eye(10)-self.b), self.h @ self.l + eps, atol=1e-10)
        mu = np.linalg.solve((np.eye(10)-self.b).T, (self.h @ self.l).T).T
        for t, y in ((0, x2), (1, self.x)):
            np.testing.assert_allclose(coupled(mu, self.x, x2, t), y, atol=1e-10)

    def test_reject_invalid(self):
        with self.assertRaises(ValueError):
            gram(self.x, np.c_[self.z, self.z[:, 0]])
        with self.assertRaises(ValueError):
            cutoff(8, 3, 2)
        with self.assertRaises(ValueError):
            validate([], "archive", "checks")
        with self.assertRaises(ValueError):
            gram(self.x, self.z, -np.ones_like(self.z))

    def test_known_chain_and_metrics(self):
        g = np.array([[1., .6, .36], [.6, 1., .6], [.36, .6, 1.]])
        truth = {(0, 1), (1, 2)}
        self.assertEqual(skeleton(g, 500, 0), truth)
        self.assertEqual(score({(0, 1)}, truth)["f1"], 2 / 3)
        self.assertEqual(distance(set(), set()), 0)
        self.assertEqual(vote([truth, {(0, 1)}, {(1, 2)}]), truth)

    def test_stratified_bootstrap(self):
        keys = [(f, d, w) for f in ("er", "layered") for d in (10, 30) for w in range(4)]
        ix = bootstrap(keys)
        self.assertEqual(ix.shape, (5000, 16))
        np.testing.assert_array_equal(ix // 4, np.tile(np.arange(16) // 4, (5000, 1)))

    def test_population_counterexample(self):
        # Independent H, e1, e2, e3. X1=H+e1, X2=e2. Both proxies have R²=1/4.
        # Z=X1+X2+e3 vs Z'=H+sqrt(3)e3. Conditional correlation differs.
        x = np.array([[1., 1., 0., 0.], [0., 0., 1., 0.]])
        for z, target in [(np.ones(4), -1/np.sqrt(3)), (np.array([1., 0., 0., np.sqrt(3)]), 0.)]:
            self.assertAlmostEqual(z[0]**2 / (z @ z), .25)
            k = x @ x.T - np.outer(x @ z, x @ z) / (z @ z)
            self.assertAlmostEqual(correlations(k)(())[0, 1], target)


if __name__ == "__main__":
    unittest.main()
