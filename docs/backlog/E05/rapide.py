"""Meme calcul que scripts/proxy_sweep.py et scripts/signed_study.py, en plus rapide (test fisherz seulement).

Chaque test de PC conditionne toujours sur le meme bloc (u et le proxy). On retire ce bloc une seule fois par
covariance (complement de Schur), au lieu d'inverser toute la matrice a chaque test. Les correlations partielles
sont les memes a la precision machine. Le code de l'equipe n'est pas modifie : seule la methode est remplacee ici.

    python rapide.py proxy_sweep  --config ... --out ... --workers 6
    python rapide.py signed_study --config ... --out ... --workers 6"""
import argparse
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from cei_ivae.proxy.citests import CITester

_test_pair_origine, _partial_corr_origine = CITester.test_pair, CITester.partial_corr


def _reduite(self, cle):
    """Covariance des X une fois retires u et le proxy, en listes Python (acces rapide)."""
    cache = self.__dict__.setdefault("_reduites", {})
    if cle not in cache:
        C, d = self._covariance(cle), self.d
        R = C[:d, :d]
        if C.shape[0] > d:
            R = R - C[:d, d:] @ np.linalg.pinv(C[d:, d:]) @ C[d:, :d]
        cache[cle] = (R.tolist(), C.shape[0] - d)
    return cache[cle]


def _rho(R, i, j, S):
    """Correlation partielle de (i, j) sachant S par elimination de Gauss sur une matrice de taille |S| + 2."""
    idx = [*S, i, j]
    M = [[R[a][b] for b in idx] for a in idx]
    n = len(idx)
    for k in range(n - 2):
        p, Mk = M[k][k], M[k]
        for a in range(k + 1, n):
            f = M[a][k] / p
            Ma = M[a]
            for b in range(k + 1, n):
                Ma[b] -= f * Mk[b]
    r = M[-2][-1] / math.sqrt(max(M[-2][-2] * M[-1][-1], 1e-300))
    return min(max(r, -0.9999999), 0.9999999)


def test_pair(self, i, j, S=()):
    if self.method != "fisherz":
        return _test_pair_origine(self, i, j, S)
    self.n_tests += 1
    R, bloc = _reduite(self, self._pair_key(i, j))
    dof = max(self.n - len(S) - bloc - 3, 1)
    return math.erfc(abs(math.sqrt(dof) * math.atanh(_rho(R, i, j, S))) / math.sqrt(2))


def partial_corr(self, i, j, S=()):
    if self.method != "fisherz":
        return _partial_corr_origine(self, i, j, S)
    return _rho(_reduite(self, self._pair_key(i, j))[0], i, j, S)


CITester.test_pair, CITester.partial_corr = test_pair, partial_corr     # aussi dans chaque processus ouvrier

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("etude", choices=["proxy_sweep", "signed_study"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--match", help="proxy_sweep : seulement les taches dont le nom contient ce motif")
    a = ap.parse_args()
    if a.etude == "proxy_sweep":
        from cei_ivae.proxy.sweep import run_sweep
        run_sweep(a.config, a.out, workers=a.workers, match=a.match)
    else:
        from cei_ivae.proxy.signed_study import run_study
        sys.exit(run_study(a.config, a.out, workers=a.workers) > 0)
