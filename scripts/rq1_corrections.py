"""RQ1, sous-question 1.6 : quelle correction rend a PC le comportement de l'oracle ?

Sur des proxys bruites de qualite fixee (z = H + bruit, mecanisme M1 seul), on compare
PC (pc_always, test de Fisher) avec plusieurs facons de traiter la confusion residuelle :

  fisher              le test de base, alpha = 0,01
  alpha_n             alpha qui diminue avec N : alpha = 0,01 x 1000 / N
  pertinence_<d>      test de pertinence : la paire est jugee independante si |rho| < d,
                      meme quand l'ecart est statistiquement significatif
  corrige_connu       correction de la covariance : on retire de Var(z) la variance du bruit du
                      proxy, supposee connue (borne haute : en pratique elle ne l'est pas)
  corrige_replicats   meme correction, sans connaitre le bruit : deux proxys independants z1, z2
                      (par exemple deux graines d'un encodeur) ; Cov(z1, z2) estime Var(H) et la
                      moyenne de Cov(X, z1) et Cov(X, z2) estime Cov(X, H). C'est la methode des
                      mesures repetees de la litterature sur l'erreur de mesure.

Pourquoi la correction marche (formule verifiee numeriquement) : sachant X_S et z, il reste
Cov(X_a, X_b | X_S, z) = c_a' T c_b avec T = (V_S^-1 + Sigma_eta^-1)^-1, ou V_S = Cov(H | X_S)
et Sigma_eta la covariance du bruit du proxy. Remplacer Cov(z) par Cov(H) revient a faire T = 0.

Mesures : part des paires confondues reliees a tort, rappel des vraies aretes, faux liens entre
paires non confondues.

Usage :
  python scripts/rq1_corrections.py --workers 2
  python scripts/rq1_corrections.py --hidden-children 5 --n 1000 5000 --graines 0 1 --workers 2
"""
import argparse
import itertools
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from cei_ivae.proxy import ProxyDataConfig, ProxySpec, build_proxy, make_dataset
from cei_ivae.proxy.citests import CITester
from cei_ivae.proxy.learners import pc_always
from cei_ivae.proxy.metrics import x_graph_metrics

ALPHA = 0.01


class TesteurPertinence(CITester):
    """Fisher, mais |rho| < delta compte comme une independance."""

    def __init__(self, *args, delta=0.05, **kwargs):
        super().__init__(*args, **kwargs)
        self.delta = delta

    def _fisher(self, C, a, b, cond):
        idx = [a, b, *cond]
        P = np.linalg.pinv(C[np.ix_(idx, idx)])
        r = -P[0, 1] / np.sqrt(max(P[0, 0] * P[1, 1], 1e-300))
        if abs(r) < self.delta:
            return 1.0
        return super()._fisher(C, a, b, cond)


class TesteurCorrige(CITester):
    """Fisher sur une covariance corrigee de l'erreur du proxy.

    bruit : variances du bruit de chaque composante du proxy (correction "connue"), ou
    Z2 : un second proxy independant du premier (correction par mesures repetees)."""

    def __init__(self, *args, bruit=None, Z2=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.bruit, self.Z2 = bruit, Z2

    def _covariance(self, key):
        C = self._cov.get(key)
        if C is not None:
            return C
        C = super()._covariance(key).copy()
        n_xe = self._C_xe.shape[0]
        if self.bruit is not None:
            k = C.shape[0] - n_xe
            C[n_xe:, n_xe:] -= np.diag(self.bruit[:k])
        elif self.Z2 is not None:
            Z1 = self.block(key)
            Z2 = self.Z2[self.rows]
            Z1c, Z2c = Z1 - Z1.mean(0), Z2 - Z2.mean(0)
            croise = Z1c.T @ Z2c / (self.n - 1)
            C[n_xe:, n_xe:] = (croise + croise.T) / 2
            cov_x2 = self._Xe_c.T @ Z2c / (self.n - 1)
            C[:n_xe, n_xe:] = (C[:n_xe, n_xe:] + cov_x2) / 2
            C[n_xe:, :n_xe] = C[:n_xe, n_xe:].T
        # la covariance corrigee peut perdre sa positivite par bruit d'estimation : on la projette
        valeurs, vecteurs = np.linalg.eigh((C + C.T) / 2)
        C = (vecteurs * np.clip(valeurs, 1e-6, None)) @ vecteurs.T
        self._cov[key] = C
        return C


def une_tache(args):
    cfg, graine, r2 = args
    ds = make_dataset(cfg, graine)
    X, H = ds.X, ds.H
    p1 = build_proxy(ProxySpec(kind="noisy_oracle", r2=r2), X, ds.U, H, seed=graine)
    p2 = build_proxy(ProxySpec(kind="noisy_oracle", r2=r2), X, ds.U, H, seed=graine + 1000)
    Z2 = p2.get(())
    bruit = (1.0 / r2 - 1.0) * H.var(0)
    n = len(X)
    variantes = {
        "fisher": (CITester(X, p1), ALPHA),
        "alpha_n": (CITester(X, p1), ALPHA * min(1.0, 1000 / n)),
        "pertinence_0.05": (TesteurPertinence(X, p1, delta=0.05), ALPHA),
        "pertinence_0.1": (TesteurPertinence(X, p1, delta=0.1), ALPHA),
        "corrige_connu": (TesteurCorrige(X, p1, bruit=bruit), ALPHA),
        "corrige_replicats": (TesteurCorrige(X, p1, Z2=Z2), ALPHA),
    }
    lignes = []
    for nom, (testeur, alpha) in variantes.items():
        res = pc_always(testeur, alpha=alpha, max_k=3, footprints=False, orient_edges=False)
        m = x_graph_metrics(ds.truth, res)
        lignes.append({"variante": nom, "n_samples": n, "hidden_children": cfg.hidden_children,
                       "r2": r2, "graine": graine, "alpha": alpha, **m})
    return lignes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden-children", type=int, nargs="+", default=[5, 15])
    parser.add_argument("--n", type=int, nargs="+", default=[1000, 5000, 20000])
    parser.add_argument("--r2", type=float, nargs="+", default=[0.8, 0.9, 0.95])
    parser.add_argument("--graines", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--sortie", default="results/proxy/rq1_corrections.csv")
    args = parser.parse_args()

    taches = [(ProxyDataConfig(n_observed=30, hidden_children=c, n_samples=n), g, r2)
              for c, n, g, r2 in itertools.product(args.hidden_children, args.n, args.graines, args.r2)]
    print(f"{len(taches)} mondes x 6 variantes", flush=True)
    lignes = []
    with Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(une_tache, taches), 1):
            lignes += res
            print(f"[{i}/{len(taches)}]", flush=True)
    d = pd.DataFrame(lignes)
    sortie = Path(args.sortie)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(sortie, index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(f"\necrit : {sortie}\n")
    for mesure in ["frac_confounded_pairs_linked", "proj_recall", "spurious_other"]:
        print(f"=== {mesure} ===")
        print(d.pivot_table(index="variante", columns=["hidden_children", "n_samples"], values=mesure).round(2))


if __name__ == "__main__":
    main()
