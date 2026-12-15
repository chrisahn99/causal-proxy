"""LRpS : précision observée = creuse - faible rang (Chandrasekaran, Parrilo, Willsky 2012).

min  <R, C> - logdet R + alpha ||S||_1 (hors diagonale) + beta tr(L)
s.c. R = S - L, L semi-définie positive
résolu par ADMM (Ma, Xue, Zou 2013), sur la matrice de corrélation C.
Utilisation en découverte causale (Frot, Nandy, Maathuis 2019) : la covariance
S^-1 est débarrassée de l'effet des variables cachées, puis passée à PC ou GES.
"""

import numpy as np


def _soft(A, t):
    return np.sign(A) * np.maximum(np.abs(A) - t, 0.0)


def lrps(C, alpha, beta, mu=0.1, iterations=1000, tol=1e-6):
    """Renvoie (S, L) avec S creuse, L semi-définie positive, à partir de la corrélation C."""
    d = len(C)
    S = np.eye(d)
    L = np.zeros((d, d))
    Lam = np.zeros((d, d))
    hors_diag = ~np.eye(d, dtype=bool)
    for _ in range(iterations):
        K = (S - L) - mu * (C - Lam)
        K = (K + K.T) / 2
        val, vec = np.linalg.eigh(K)
        R = vec @ np.diag((val + np.sqrt(val ** 2 + 4 * mu)) / 2) @ vec.T
        A = R + L - mu * Lam
        S_nouv = np.where(hors_diag, _soft(A, alpha * mu), A)
        B = S_nouv - R + mu * Lam - mu * beta * np.eye(d)
        B = (B + B.T) / 2
        val, vec = np.linalg.eigh(B)
        L_nouv = vec @ np.diag(np.maximum(val, 0.0)) @ vec.T
        Lam = Lam - (R - S_nouv + L_nouv) / mu
        ecart = np.linalg.norm(S_nouv - S) + np.linalg.norm(L_nouv - L)
        S, L = S_nouv, L_nouv
        if ecart < tol * d:
            break
    return S, L


def covariance_lrps(X, alpha, beta):
    """Covariance des X débarrassée de la partie faible rang, à l'échelle des données.
    Renvoie aussi le rang estimé de L."""
    Xc = X - X.mean(0)
    s = Xc.std(0)
    C = np.corrcoef(Xc.T)
    S, L = lrps(C, alpha, beta)
    val, vec = np.linalg.eigh((S + S.T) / 2)
    S_inv = vec @ np.diag(1 / np.clip(val, 1e-6, None)) @ vec.T
    rang = int((np.linalg.eigvalsh(L) > 1e-4 * max(np.trace(L), 1e-12)).sum())
    return S_inv * np.outer(s, s), rang


def pseudo_donnees(X, Sigma):
    """Données de même taille dont la covariance empirique vaut exactement Sigma
    (pour les scores gaussiens comme le BIC de GES, qui ne dépendent que de la covariance)."""
    Xc = X - X.mean(0)
    C = np.cov(Xc.T)
    val, vec = np.linalg.eigh(C)
    blanc = Xc @ vec @ np.diag(1 / np.sqrt(np.clip(val, 1e-12, None))) @ vec.T
    val, vec = np.linalg.eigh(Sigma)
    return blanc @ vec @ np.diag(np.sqrt(np.clip(val, 0, None))) @ vec.T
