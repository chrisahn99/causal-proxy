"""RQ1 : protocole de validation (voir PROTOCOLE.md).

Trois modes :
    --mode dev          réglage des hyperparamètres sur les graines de mise au point (sans iVAE neuronal)
    --mode principal    comparaison aux baselines sur les graines d'évaluation (Ruche)
    --mode nonlineaire  test d'indépendance non linéaire (GCM) contre Fisher (Ruche)

Exemples :
    python rq1_protocole.py --mode dev --local --workers 2
    python rq1_protocole.py --mode principal --compter
    python rq1_protocole.py --mode principal --tache 0
    python rq1_protocole.py --mode principal --fusionner
"""

import argparse
import glob
import itertools
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from cei_ivae.proxy import ProxyDataConfig, make_dataset
from cei_ivae.proxy.citests import CITester
from cei_ivae.proxy.learners import nodes_learner, pc_always
from cei_ivae.synthetic.evaluate import graph_scores
from lrps import covariance_lrps, pseudo_donnees
from rq1_correction_apprise import ivae_lineaire
from rq1_directions import init_contraste_u, ivae_lineaire_glasso
from rq1_proxy_appris import projeter_psd, r2_bloc

# ------------------------------------------------------------------ plan d'expérience (fixé a priori)
GRAINES_DEV = list(range(0, 5))
GRAINES_EVAL = list(range(1000, 1030))
ALPHA_PC = 0.01
MAX_K = 3
PRESET_IVAE = "base"
GRILLE_GLASSO = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
GRILLE_LRPS = [(a, b) for a in [0.01, 0.02, 0.05, 0.1] for b in [0.02, 0.05, 0.1, 0.2]]
FICHIER_HYPER = "hyperparametres.json"


def configs_principales():
    sortie = []
    for mecanisme, role in [("linear", "A"), ("mlp", "A"), ("linear", "B")]:
        for k, degre, n in itertools.product([5, 15], [0.0, 1.0, 2.0], [1000, 5000]):
            sortie.append(dict(mecanisme=mecanisme, role=role, k=k, degre=degre, n=n))
    return sortie


def configs_nonlineaires():
    return [dict(mecanisme=m, role="A", k=k, degre=deg, n=2000)
            for m, k, deg in itertools.product(["linear", "mlp"], [5, 15], [1.0, 2.0])]


def taches(mode):
    if mode == "dev":
        return [(c, g) for c in configs_principales() for g in GRAINES_DEV]
    if mode == "principal":
        return [(c, g) for c in configs_principales() for g in GRAINES_EVAL]
    return [(c, g) for c in configs_nonlineaires() for g in GRAINES_EVAL]


# ------------------------------------------------------------------ tests avec bloc latent corrigé
class BlocFixe:
    """Fournisseur minimal pour CITester : un seul bloc latent, identique pour toutes les paires."""

    def __init__(self, Z):
        self.Z = np.asarray(Z, float)
        self.k = self.Z.shape[1]

    def get(self, key=()):
        return self.Z

    def pair_key(self, i, j):
        return ()

    def node_key(self, j):
        return ()


class TesteurCorrige(CITester):
    """CITester (Fisher) dont le bloc latent de la covariance reçoit la correction
    Cov(H) = Cov(z) + E[Cov(z | x, u)] (moyenne a posteriori), puis projection SDP."""

    def __init__(self, X, Z, correction=None, **kw):
        super().__init__(X, provider=BlocFixe(Z) if Z.shape[1] else None, **kw)
        self.correction = correction
        self._cov_corr = {}

    def _covariance(self, key):
        if key not in self._cov_corr:
            C = super()._covariance(key).copy()
            if self.correction is not None:
                k = self.correction.shape[0]
                C[-k:, -k:] += self.correction
                C = projeter_psd(C)
            self._cov_corr[key] = C
        return self._cov_corr[key]


# ------------------------------------------------------------------ calibration sur paires nulles
def paires_nulles(truth):
    """Paires non adjacentes dans le graphe X-X, avec un ensemble séparateur valide si H est
    conditionné : les parents observés du nœud qui n'est pas ancêtre de l'autre (Markov local)."""
    D = (np.asarray(truth.D) != 0).astype(int)
    d = len(D)
    anc = D.copy()
    for _ in range(d):
        anc = ((anc + anc @ D) > 0).astype(int)
    paires = []
    for i, j in itertools.combinations(range(d), 2):
        if D[i, j] or D[j, i]:
            continue
        a, b = (j, i) if anc[i, j] else (i, j)       # a n'est pas ancêtre de b
        S = tuple(int(p) for p in np.flatnonzero(D[:, a]) if p != b)
        paires.append((a, b, S, bool(np.asarray(truth.confounded)[i, j])))
    return paires


def taux_rejet(testeur, paires, seuil=0.05):
    p = np.array([testeur.test_pair(a, b, S) for a, b, S, _ in paires])
    conf = np.array([c for *_, c in paires])
    sortie = dict(rejet_nul=float((p < seuil).mean()) if len(p) else np.nan)
    sortie["rejet_nul_confondu"] = float((p[conf] < seuil).mean()) if conf.any() else np.nan
    sortie["rejet_nul_autre"] = float((p[~conf] < seuil).mean()) if (~conf).any() else np.nan
    return sortie


# ------------------------------------------------------------------ briques des méthodes
def blanchiment(Xc, U, q, alpha, graine, croise):
    """Précision creuse du bruit (modèle linéaire initialisé par u) puis y = x L, Theta = L L^T.
    croise=True : Theta estimée sur l'autre moitié des lignes (découpage croisé)."""
    n = len(Xc)
    if not croise:
        plis = [(np.arange(n), np.arange(n))]
    else:
        perm = np.random.default_rng(graine + 555).permutation(n)
        a, b = perm[: n // 2], perm[n // 2:]
        plis = [(a, b), (b, a)]
    Y = np.zeros_like(Xc)
    for appr, appl in plis:
        W_u = init_contraste_u(Xc[appr], U[appr], q)
        _, _, modele = ivae_lineaire_glasso(Xc[appr], U[appr], q, alpha, graine=graine, W_init=W_u,
                                            retour_modele=True)
        T = (modele["Theta"] + modele["Theta"].T) / 2
        val, vec = np.linalg.eigh(T)
        L = np.linalg.cholesky(vec @ np.diag(np.clip(val, 1e-6, None)) @ vec.T)
        Y[appl] = Xc[appl] @ L
    return Y / Y.std(0)


def ecart_spectral(Xc, U, q):
    env = U.argmax(1)
    covs = [np.cov(Xc[env == e].T) for e in range(env.max() + 1)]
    m = np.mean(covs, axis=0)
    v = np.sort(np.linalg.eigvalsh(sum((c - m) @ (c - m) for c in covs)))[::-1]
    return float(v[q - 1] / v[q])


def scores(truth, adj, oriente=True):
    s = graph_scores(truth, adj, oriented=oriente)
    garder = ["proj_f1", "proj_precision", "proj_recall", "proj_shd", "frac_confounded_pairs_linked",
              "spurious_other", "n_est_edges"]
    return {c: s[c] for c in garder}


def monde(config, graine):
    cfg = ProxyDataConfig(n_observed=30, n_hidden=3, hidden_children=config["k"], n_samples=config["n"],
                          expected_degree=config["degre"], mechanism=config["mecanisme"],
                          u_role=config["role"])
    return make_dataset(cfg, graine)


# ------------------------------------------------------------------ mode dev
def tache_dev(args):
    config, graine = args
    ds = monde(config, graine)
    X, U, H, truth = ds.X, ds.U, ds.H, ds.truth
    Xc = X - X.mean(0)
    q = H.shape[1]
    lignes = []

    def noter(methode, adj, **extra):
        lignes.append(dict(**config, graine=graine, methode=methode, **scores(truth, adj), **extra))

    for a in GRILLE_GLASSO:
        Y = blanchiment(Xc, U, q, a, graine, croise=True)
        Z, post, _ = ivae_lineaire(Y - Y.mean(0), U, q, graine=graine)
        noter("structure_lin_cf_corrige", pc_always(TesteurCorrige(X, Z, post), ALPHA_PC, MAX_K,
                                                    footprints=False).adj, glasso=a)
    for a, b in GRILLE_LRPS:
        Sig, rang = covariance_lrps(X, a, b)
        res = pc_always(CITester(pseudo_donnees(X, Sig)), ALPHA_PC, MAX_K, footprints=False)
        noter("lrps_pc", res.adj, lrps_alpha=a, lrps_beta=b, rang=rang)
    return lignes


def choisir_hyper(df):
    """Choix figé : meilleure F1 moyenne du squelette X-X sur les tâches de mise au point avec
    liens X-X (degré >= 1). Sans lien X-X, la F1 est dégénérée (0 dès un seul faux lien)."""
    df = df[df.degre > 0]
    s = df[df.methode == "structure_lin_cf_corrige"].groupby("glasso").proj_f1.mean()
    l = df[df.methode == "lrps_pc"].groupby(["lrps_alpha", "lrps_beta"]).proj_f1.mean()
    hyper = dict(glasso=float(s.idxmax()), lrps_alpha=float(l.idxmax()[0]), lrps_beta=float(l.idxmax()[1]),
                 f1_dev_glasso=s.round(4).to_dict(),
                 f1_dev_lrps={f"{a}_{b}": round(v, 4) for (a, b), v in l.items()})
    return hyper


# ------------------------------------------------------------------ mode principal
def tache_principale(config, graine, hyper):
    import torch

    from rq1_correction_ivae_neuronal import ivae_neuronal
    torch.set_num_threads(1)
    ds = monde(config, graine)
    X, U, H, truth = ds.X, ds.U, ds.H, ds.truth
    Xc = X - X.mean(0)
    q = H.shape[1]
    lineaire = config["mecanisme"] == "linear"
    nulles = paires_nulles(truth) if lineaire else []
    lignes = []
    diag = ecart_spectral(Xc, U, q)

    def avec_testeur(methode, testeur, Z=None):
        t0 = time.time()
        res = pc_always(testeur, ALPHA_PC, MAX_K, footprints=False)
        ligne = dict(**config, graine=graine, methode=methode, **scores(truth, res.adj),
                     r2_h=r2_bloc(H, Z) if Z is not None and Z.shape[1] else np.nan,
                     ecart_spectral=diag, secondes=round(time.time() - t0, 2))
        if nulles:
            ligne.update(taux_rejet(testeur, nulles))
        lignes.append(ligne)

    def avec_adj(methode, adj, oriente, t0):
        lignes.append(dict(**config, graine=graine, methode=methode, **scores(truth, adj, oriente),
                           ecart_spectral=diag, secondes=round(time.time() - t0, 2)))

    # oracle et baselines
    avec_testeur("oracle_vrai_H", TesteurCorrige(X, H), H)
    avec_testeur("pc_x", CITester(X))
    avec_testeur("pc_u", CITester(X, extra=U[:, 1:]))
    t0 = time.time()
    avec_adj("fci_x", nodes_learner("fci_nodes", X, np.zeros((len(X), 0)), alpha=ALPHA_PC, max_k=MAX_K).adj,
             False, t0)
    Sig, _ = covariance_lrps(X, hyper["lrps_alpha"], hyper["lrps_beta"])
    Xl = pseudo_donnees(X, Sig)
    avec_testeur("lrps_pc", CITester(Xl))
    t0 = time.time()
    avec_adj("lrps_ges", nodes_learner("ges_nodes", Xl, np.zeros((len(X), 0))).adj, True, t0)
    # iVAE de l'équipe
    Zn, post_n, _ = ivae_neuronal(X, U, q, graine, PRESET_IVAE)
    avec_testeur("ivae_neuronal", TesteurCorrige(X, Zn), Zn)
    avec_testeur("ivae_neuronal_corrige", TesteurCorrige(X, Zn, post_n), Zn)
    # notre méthode : bruit structuré + correction (version linéaire, puis neuronale)
    Yi = blanchiment(Xc, U, q, hyper["glasso"], graine, croise=False)
    Yc = blanchiment(Xc, U, q, hyper["glasso"], graine, croise=True)
    Zl, post_l, _ = ivae_lineaire(Yc - Yc.mean(0), U, q, graine=graine)
    avec_testeur("structure_lin_cf_corrige", TesteurCorrige(X, Zl, post_l), Zl)
    Zi, post_i, _ = ivae_neuronal(Yi, U, q, graine, PRESET_IVAE)
    avec_testeur("structure_neuronal_corrige", TesteurCorrige(X, Zi, post_i), Zi)
    Zc, post_c, _ = ivae_neuronal(Yc, U, q, graine, PRESET_IVAE)
    avec_testeur("structure_neuronal_cf", TesteurCorrige(X, Zc), Zc)
    avec_testeur("structure_neuronal_cf_corrige", TesteurCorrige(X, Zc, post_c), Zc)
    return lignes


# ------------------------------------------------------------------ mode non linéaire
def tache_nonlineaire(config, graine, hyper):
    import torch

    from rq1_correction_ivae_neuronal import ivae_neuronal
    torch.set_num_threads(1)
    ds = monde(config, graine)
    X, U, H, truth = ds.X, ds.U, ds.H, ds.truth
    Xc = X - X.mean(0)
    q = H.shape[1]
    Zn, _, _ = ivae_neuronal(X, U, q, graine, PRESET_IVAE)
    Yc = blanchiment(Xc, U, q, hyper["glasso"], graine, croise=True)
    Zc, _, _ = ivae_neuronal(Yc, U, q, graine, PRESET_IVAE)
    lignes = []
    for nom, Z in [("vrai_H", H), ("aucun", np.zeros((len(X), 0))), ("ivae_neuronal", Zn),
                   ("structure_neuronal_cf", Zc)]:
        for test in ["fisherz", "gcm"]:
            t0 = time.time()
            testeur = CITester(X, provider=BlocFixe(Z) if Z.shape[1] else None, method=test, seed=graine)
            res = pc_always(testeur, ALPHA_PC, MAX_K, footprints=False)
            lignes.append(dict(**config, graine=graine, methode=nom, test=test, **scores(truth, res.adj),
                               r2_h=r2_bloc(H, Z) if Z.shape[1] else np.nan,
                               secondes=round(time.time() - t0, 2)))
    return lignes


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dev", "principal", "nonlineaire"], required=True)
    ap.add_argument("--tache", type=int)
    ap.add_argument("--compter", action="store_true")
    ap.add_argument("--fusionner", action="store_true")
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    liste = taches(a.mode)
    dossier = f"resultats_{a.mode}"
    if a.compter:
        print(len(liste))
        return
    if a.mode == "dev" and a.local:
        lignes = []
        with Pool(a.workers) as pool:
            for i, res in enumerate(pool.imap_unordered(tache_dev, liste), 1):
                lignes += res
                print(f"[{i}/{len(liste)}]", flush=True)
        df = pd.DataFrame(lignes)
        df.to_csv("dev.csv", index=False)
        hyper = choisir_hyper(df)
        with open(FICHIER_HYPER, "w") as f:
            json.dump(hyper, f, indent=2)
        print(json.dumps(hyper, indent=2))
        return
    if a.fusionner:
        df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{dossier}/tache_*.csv"))])
        df.to_csv(f"{a.mode}.csv", index=False)
        print(f"{len(df)} lignes, {df.graine.nunique()} graines")
        return
    with open(FICHIER_HYPER) as f:
        hyper = json.load(f)
    os.makedirs(dossier, exist_ok=True)
    config, graine = liste[a.tache]
    fonction = tache_principale if a.mode == "principal" else tache_nonlineaire
    pd.DataFrame(fonction(config, graine, hyper)).to_csv(f"{dossier}/tache_{a.tache:04d}.csv", index=False)


if __name__ == "__main__":
    main()
