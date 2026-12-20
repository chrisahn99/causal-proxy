"""RQ1, sous-question 1.2 : formule fermee de la correlation residuelle rho_res, et sa verification.

Modele lineaire gaussien. Pour une paire confondue (a, b) separee par (X_S, H), avec un proxy
z = H + eta (bruit eta independant, de covariance Sigma_eta) :

  Cov(X_a, X_b | X_S, z) = c_a' T c_b,   avec   T = (V_S^-1 + Sigma_eta^-1)^-1,   V_S = Cov(H | X_S)

ou c_a est le vecteur des coefficients de H dans la regression de X_a sur (X_S, H), et
Var(X_a | X_S, z) = c_a' T c_a + sigma_a^2 (sigma_a^2 : variance residuelle de X_a sachant X_S, H).
Donc rho_res = c_a' T c_b / sqrt((c_a' T c_a + sigma_a^2)(c_b' T c_b + sigma_b^2)).

Lecture : T est la variance de H qui reste inconnue une fois X_S et z connus. Un meilleur proxy
(Sigma_eta petit) ou un ensemble S qui contient d'autres enfants de H (V_S petit) la reduisent.
Cas simple (un confondeur, S vide, Var(H) = 1) : T = 1 - R2 et rho_res = s(1 - R2) / (1 + s(1 - R2)).

Le script compare la formule a la correlation partielle calculee directement, sur 200 000 lignes.

Usage :
  python scripts/rq1_formule.py
"""
import numpy as np

from cei_ivae.proxy import ProxyDataConfig, ProxySpec, build_proxy, make_dataset


def residu(y, W):
    W = np.column_stack([np.ones(len(y)), W])
    return y - W @ np.linalg.lstsq(W, y, rcond=None)[0]


def correlation_partielle(a, b, W):
    return float(np.corrcoef(residu(a, W), residu(b, W))[0, 1])


def rho_formule(X, H, a, b, S, var_bruit):
    XS = X[:, S] if S else np.zeros((len(X), 0))
    RH = np.column_stack([residu(H[:, k], XS) for k in range(H.shape[1])])
    V = np.atleast_2d(np.cov(RH, rowvar=False))
    T = np.linalg.inv(np.linalg.inv(V) + np.diag(1.0 / var_bruit))
    W = np.column_stack([np.ones(len(X)), XS, H])

    def coef(y):
        beta = np.linalg.lstsq(W, y, rcond=None)[0]
        return beta[-H.shape[1]:], y - W @ beta

    ca, ea = coef(X[:, a])
    cb, eb = coef(X[:, b])
    num = ca @ T @ cb + np.cov(ea, eb)[0, 1]
    return float(num / np.sqrt((ca @ T @ ca + ea.var()) * (cb @ T @ cb + eb.var())))


def main():
    lignes = []
    for enfants in (5, 15):
        for graine in range(3):
            ds = make_dataset(ProxyDataConfig(n_observed=30, hidden_children=enfants, n_samples=200000), graine)
            X, H = ds.X, ds.H
            confondues = np.triu(np.asarray(ds.truth.confounded) != 0, 1)
            D = np.asarray(ds.truth.D) != 0
            for r2 in (0.8, 0.9, 0.95):
                z = build_proxy(ProxySpec(kind="noisy_oracle", r2=r2), X, ds.U, H, seed=graine).get(())
                var_bruit = (1.0 / r2 - 1.0) * H.var(0)
                for a, b in list(zip(*np.nonzero(confondues)))[:15]:
                    S = [int(i) for i in np.flatnonzero(D[:, a] | D[:, b]) if i not in (a, b)][:3]
                    XS = X[:, S] if S else np.zeros((len(X), 0))
                    direct = correlation_partielle(X[:, a], X[:, b], np.column_stack([XS, z]))
                    lignes.append((enfants, r2, direct, rho_formule(X, H, a, b, S, var_bruit)))
    o = np.array(lignes)
    print(f"{len(o)} paires ; correlation entre calcul direct et formule : {np.corrcoef(o[:, 2], o[:, 3])[0, 1]:.4f} ;"
          f" ecart maximal : {np.abs(o[:, 2] - o[:, 3]).max():.4f}")
    for enfants in (5, 15):
        for r2 in (0.8, 0.9, 0.95):
            m = (o[:, 0] == enfants) & (o[:, 1] == r2)
            print(f"{enfants:2d} enfants, R2 = {r2} : |rho_res| moyen direct {np.abs(o[m, 2]).mean():.4f},"
                  f" formule {np.abs(o[m, 3]).mean():.4f}")


if __name__ == "__main__":
    main()
