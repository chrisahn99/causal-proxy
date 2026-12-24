"""E21 : pourquoi le bras "draw" change d'une machine a l'autre, et le correctif en une ligne.

    PYTHONPATH=src python docs/backlog/E21/controle_draw.py controle_draw.csv

Le tirage utilise les vecteurs propres de la covariance. Leur signe est arbitraire : deux machines peuvent rendre v ou -v.
On refait le graphe avec un vecteur retourne, dans deux versions : le code actuel et la racine symetrique (V racine(w) V').
Mondes : cellule centrale de l'etude corrections, graines 2100 a 2111."""
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from cei_ivae.proxy.signed_study import ProxyDataConfig, _scores, get_blocks, make_dataset, run_pc, spec_label

MONDE = {"n_samples": 20000, "n_eval": 5000, "mechanism": "linear", "n_envs": 10, "modulation": "variance", "u_role": "A",
         "n_observed": 30, "n_hidden": 3, "hidden_children": 10, "expected_degree": 2.0, "env_strength": "medium"}
PROXYS = ({"kind": "exact", "encoder": "insample"}, {"kind": "pca", "encoder": "insample"})


def tirer(blocs, graine, symetrique, retourne):
    n = len(next(iter(blocs.blocks.values())))
    bruit = np.random.default_rng([graine, 65537]).standard_normal((n, blocs.k))

    def f(cle, Z):
        w, V = np.linalg.eigh(blocs.sigma[cle])
        V = V * np.where(V[np.abs(V).argmax(0), range(V.shape[1])] < 0, -1, 1)   # meme depart sur toute machine
        if retourne:
            V = V * np.r_[-1, np.ones(V.shape[1] - 1)]
        racine = V * np.sqrt(np.maximum(w, 0))
        return Z + bruit @ (racine @ V.T if symetrique else racine).T
    return blocs.map(f, blocs.label + "+draw")


def un_monde(graine):
    cfg = ProxyDataConfig(**MONDE)
    ds = make_dataset(cfg, graine)
    ctx, lignes = ds.U[:, 1:].astype(float), []
    for p in PROXYS:
        blocs = get_blocks(p, ds, cfg, graine, 0, Path("results/cache_draw"))
        for symetrique in (False, True):
            for retourne in (False, True):
                adj, _, _ = run_pc(ds.X, tirer(blocs, graine, symetrique, retourne), ctx, correction="none", alpha=0.01, max_k=3)
                lignes.append({"graine": graine, "proxy": spec_label(p), "racine_symetrique": symetrique, "signe_retourne": retourne,
                               "graphe": hashlib.md5(np.asarray(adj).tobytes()).hexdigest()[:8], **_scores(ds.truth, adj)})
    return lignes


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex:
        t = pd.DataFrame([x for m in ex.map(un_monde, range(2100, 2112)) for x in m])
    t.to_csv(sys.argv[1], index=False)
    for (proxy, sym), g in t.groupby(["proxy", "racine_symetrique"]):
        a, b = (g[g.signe_retourne == k].set_index("graine") for k in (False, True))
        print(f"{proxy:12s} {'racine symetrique' if sym else 'code actuel':18s} graphes identiques {int((a.graphe == b.graphe).sum())}"
              f" sur {len(a)}, F1 {a.skel_f1.mean():.4f} et {b.skel_f1.mean():.4f}")
