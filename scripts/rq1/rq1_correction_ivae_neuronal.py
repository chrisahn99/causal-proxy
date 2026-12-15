"""RQ1 : correction de covariance (type Berkson) avec l'iVAE neuronal de l'équipe.

Même expérience que rq1_correction_apprise.py, mais le proxy est l'iVAE neuronal (cei_ivae).
Correction : Cov(H) = Cov(z_chapeau) + E[Cov(z | x, u)], où la variance a posteriori est la
sortie exp(logvar) de l'encodeur, moyennée sur les lignes. On l'ajoute au bloc z_chapeau.

Usage (une tâche par appel, pour un tableau de jobs SLURM) :
    python rq1_correction_ivae_neuronal.py --tache $SLURM_ARRAY_TASK_ID --dossier resultats_neuronal
Liste des tâches :
    python rq1_correction_ivae_neuronal.py --compter
Fusion à la fin :
    python rq1_correction_ivae_neuronal.py --fusionner --dossier resultats_neuronal
"""

import argparse
import glob
import itertools
import os

import numpy as np
import pandas as pd
import torch

from cei_ivae.failure_modes.grid import BUILTIN_PRESETS
from cei_ivae.failure_modes.runner import build_configs
from cei_ivae.proxy import ProxyDataConfig, ProxySpec, build_proxy, make_dataset
from cei_ivae.training import train_ivae
from rq1_correction_apprise import ivae_lineaire
from rq1_proxy_appris import mesures, pc_squelette, projeter_psd, r2_bloc

K = [5, 15]
N = [1000, 5000, 20000]
DEGRES = [0.0, 1.0, 2.0]


def liste_taches(graines, preset):
    return [(k, n, deg, g, preset) for k, n, deg, g in itertools.product(K, N, DEGRES, range(graines))]


def ivae_neuronal(X, U, q, graine, preset):
    """Entraîne l'iVAE de l'équipe ; renvoie moyenne a posteriori et variance a posteriori moyenne."""
    mc, tc = build_configs(BUILTIN_PRESETS[preset], q, graine)
    res = train_ivae(X.astype(np.float32), U.astype(np.float32), mc, tc)
    modele = res.model.cpu().eval()
    moyennes, variances = [], []
    with torch.no_grad():
        for i in range(0, len(X), 4096):
            x = torch.tensor(X[i:i + 4096], dtype=torch.float32)
            u = torch.tensor(U[i:i + 4096], dtype=torch.float32)
            m, v = modele.encoder_params(x, u)
            moyennes.append(m.numpy())
            variances.append(v.numpy())
    Z = np.concatenate(moyennes)
    var_post = np.concatenate(variances).mean(0)
    return Z, np.diag(var_post), res.best_val_loss


def une_tache(k, n, degre, graine, preset, alpha=0.01):
    torch.set_num_threads(1)
    cfg = ProxyDataConfig(n_observed=30, n_hidden=3, hidden_children=k, n_samples=n,
                          expected_degree=degre)
    ds = make_dataset(cfg, graine)
    X, U, H = ds.X, ds.U, ds.H
    d, q = X.shape[1], H.shape[1]
    Xc = X - X.mean(0)
    D = np.asarray(ds.truth.D) != 0
    adj_vrai = D | D.T
    confondu = np.asarray(ds.truth.confounded) != 0
    bloc = list(range(d, d + q))
    lignes = []

    def lancer(nom, Z, correction=None, **extra):
        C = np.cov(np.column_stack([Xc, Z]).T)
        if correction is not None:
            C[d:, d:] += correction
            C = projeter_psd(C)
        adj, _ = pc_squelette(C, d, n, bloc[:Z.shape[1]], alpha)
        lignes.append(dict(proxy=nom, k=k, n=n, degre=degre, graine=graine,
                           r2_h=r2_bloc(H, Z) if Z.shape[1] else 0.0,
                           **mesures(adj, adj_vrai, confondu), **extra))

    lancer("vrai_H", H)
    lancer("aucun", np.zeros((n, 0)))
    Zx = build_proxy(ProxySpec(kind="xproj", k="q"), X, U, H, seed=graine).get(())
    lancer("xproj_corrige", Zx, correction=np.cov((H - Zx).T))
    Zi, post_i, _ = ivae_lineaire(Xc, U, q, graine=graine)
    lancer("ivae_lin", Zi)
    lancer("ivae_lin_corrige", Zi, correction=post_i)
    Zn, post_n, perte = ivae_neuronal(X, U, q, graine, preset)
    lancer("ivae_neuronal", Zn, perte_val=perte)
    lancer("ivae_neuronal_corrige", Zn, correction=post_n, perte_val=perte,
           var_post_moy=float(np.trace(post_n) / q), var_z_moy=float(Zn.var(0).mean()))
    return lignes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tache", type=int)
    ap.add_argument("--graines", type=int, default=10)
    ap.add_argument("--preset", default="base")
    ap.add_argument("--dossier", default="resultats_neuronal")
    ap.add_argument("--compter", action="store_true")
    ap.add_argument("--fusionner", action="store_true")
    a = ap.parse_args()
    taches = liste_taches(a.graines, a.preset)
    if a.compter:
        print(len(taches))
        return
    if a.fusionner:
        df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{a.dossier}/tache_*.csv"))])
        df.to_csv("correction_ivae_neuronal.csv", index=False)
        print(f"{df.graine.nunique()} graines, {len(df)} lignes")
        pd.set_option("display.width", 250)
        for m in ["conf_relies", "faux_autres", "rappel", "r2_h"]:
            print(f"\n=== {m} ===")
            print(df.pivot_table(index="proxy", columns=["degre", "k", "n"], values=m).round(2).to_string())
        return
    os.makedirs(a.dossier, exist_ok=True)
    lignes = une_tache(*taches[a.tache])
    pd.DataFrame(lignes).to_csv(f"{a.dossier}/tache_{a.tache:04d}.csv", index=False)


if __name__ == "__main__":
    main()
