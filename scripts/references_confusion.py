"""Methodes de reference pour la decouverte causale avec confondeurs caches.

  fci_graphe       : FCI (causal-learn). Les aretes bidirigees a <-> b signalent une
                     confusion et non un lien causal : on les retire du graphe evalue
                     (option garder_bidir pour les conserver).
  lrps             : decomposition "faible rang + parcimonieux" de Frot, Nandy, Maathuis
                     (JRSSB 2019) : precision observee = S - L, S creuse (le DAG),
                     L de faible rang (la confusion). Reglage par EBIC, comme dans l'article
                     (la vraisemblance sur validation choisit toujours la penalite la plus
                     faible et un L de rang presque plein).
  lrps_ges / lrps_pc : GES (comme dans l'article) ou PC sur la covariance deconfondue S^-1.

Les tiers (u ou latents avant X) sont geres comme dans experience_ivae_ameliore.py.
"""
import contextlib
import io

import numpy as np
import pandas as pd
from causallearn.graph.GraphNode import GraphNode
from causallearn.search.ConstraintBased.FCI import fci
from causallearn.search.ConstraintBased.PC import pc
from causallearn.search.ScoreBased.GES import ges
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge

from evaluate_corpus import causallearn_to_adjacency, standardize


# ---------- FCI ----------

def pag_vers_adjacence(G, noms, garder_bidir=False):
    """Convertit une PAG causal-learn en matrice d'adjacence (convention A[i, j] = 1 : i -> j).

    Codes causal-learn : G[i, j] est la marque cote i de l'arete i - j
    (-1 queue, 1 fleche, 2 cercle). i -> j : G[i, j] = -1 et G[j, i] = 1.
    Toute autre arete (o->, o-o, <->) est notee sans orientation (A[i, j] = A[j, i] = 1).
    """
    p = len(noms)
    A = np.zeros((p, p), dtype=int)
    for i in range(p):
        for j in range(i + 1, p):
            if G[i, j] == 0 and G[j, i] == 0:
                continue
            if G[i, j] == 1 and G[j, i] == 1 and not garder_bidir:
                continue  # a <-> b : confusion detectee, pas de lien causal
            if G[i, j] == -1 and G[j, i] == 1:
                A[i, j] = 1
            elif G[j, i] == -1 and G[i, j] == 1:
                A[j, i] = 1
            else:
                A[i, j] = A[j, i] = 1
    return pd.DataFrame(A, index=noms, columns=noms)


def fci_graphe(observees, alpha, avant=None, garder_bidir=False):
    """FCI sur [avant, observees] ; 'avant' (par exemple u) dans un tier anterieur.
    Renvoie le graphe restreint aux variables observees."""
    if avant is None or avant.shape[1] == 0:
        donnees, connaissance = observees, None
    else:
        donnees = pd.concat([avant.reset_index(drop=True), observees.reset_index(drop=True)], axis=1)
        connaissance = BackgroundKnowledge()
        for i in range(donnees.shape[1]):
            connaissance.add_node_to_tier(GraphNode(f"X{i + 1}"), 0 if i < avant.shape[1] else 1)
    with contextlib.redirect_stdout(io.StringIO()):  # FCI affiche les orientations
        G, _ = fci(standardize(donnees), "fisherz", alpha, background_knowledge=connaissance,
                   show_progress=False, verbose=False)
    adj = pag_vers_adjacence(G.graph, list(donnees.columns), garder_bidir)
    noms = list(observees.columns)
    return adj.loc[noms, noms]


# ---------- LRpS (Frot, Nandy, Maathuis 2019) ----------

def _resoudre_lrps(sigma, eta, gamma):
    import cvxpy as cp
    p = sigma.shape[0]
    S = cp.Variable((p, p), symmetric=True)
    L = cp.Variable((p, p), PSD=True)
    hors_diag = 1 - np.eye(p)
    objectif = (cp.trace((S - L) @ sigma) - cp.log_det(S - L)
                + eta * (gamma * cp.sum(cp.abs(cp.multiply(hors_diag, S))) + cp.trace(L)))
    probleme = cp.Problem(cp.Minimize(objectif))
    try:
        probleme.solve(solver=cp.SCS, max_iters=5000, eps=1e-5)
    except cp.error.SolverError:
        return None, None
    if S.value is None:
        return None, None
    return S.value, L.value


def _log_vraisemblance(precision, sigma):
    signe, logdet = np.linalg.slogdet(precision)
    if signe <= 0:
        return -np.inf
    return logdet - np.trace(precision @ sigma)


def _rang(L, seuil=0.05):
    valeurs = np.linalg.eigvalsh((L + L.T) / 2)
    return int((valeurs > seuil).sum())


def lrps(X, etas=(0.1, 0.25, 0.5, 1.0, 2.0), gammas=(0.2, 0.3, 0.45, 0.6), gamma_ebic=0.5):
    """X : (n, p) standardise. eta est multiplie par sqrt(p / n) (vitesse theorique).
    gamma est le poids relatif de la parcimonie ; en dessous de 0.2, L est nul (teste).
    EBIC = -2 log-vraisemblance + ddl (log n + 4 gamma_ebic log p), avec
    ddl = aretes de S (correlation partielle > 0.01) + parametres d'un L de rang r
    (r p - r (r - 1) / 2) ; r = valeurs propres de L > 0.05.
    Renvoie S, L, le rang de L et les reglages choisis."""
    n, p = X.shape
    sigma = np.cov(X, rowvar=False)
    echelle = np.sqrt(p / n)
    meilleur, choix = np.inf, None
    for eta in etas:
        for gamma in gammas:
            S, L = _resoudre_lrps(sigma, eta * echelle, gamma)
            if S is None:
                continue
            log_v = n / 2 * _log_vraisemblance(S - L, sigma)
            r = _rang(L)
            d = np.sqrt(np.abs(np.diag(S)))
            aretes = int((np.abs(np.triu(S / np.outer(d, d), 1)) > 0.01).sum())
            ddl = aretes + r * p - r * (r - 1) / 2
            ebic = -2 * log_v + ddl * (np.log(n) + 4 * gamma_ebic * np.log(p))
            if ebic < meilleur:
                meilleur, choix = ebic, (eta, gamma, S, L, r)
    if choix is None:
        raise RuntimeError("LRpS : aucune resolution n'a abouti")
    eta, gamma, S, L, r = choix
    return S, L, r, {"lrps_eta": eta, "lrps_gamma": gamma}


def _covariance_deconfondue(S):
    C = np.linalg.inv((S + S.T) / 2)
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


def _donnees_de_covariance(X, C):
    """Pseudo-donnees dont la covariance empirique vaut exactement C (pour PC/fisherz)."""
    Xc = X - X.mean(axis=0)
    sigma = np.cov(Xc, rowvar=False)
    valeurs, vecteurs = np.linalg.eigh(sigma)
    blanchiment = vecteurs @ np.diag(valeurs ** -0.5) @ vecteurs.T
    valeurs_c, vecteurs_c = np.linalg.eigh(C)
    racine_c = vecteurs_c @ np.diag(np.sqrt(np.clip(valeurs_c, 1e-10, None))) @ vecteurs_c.T
    return Xc @ blanchiment @ racine_c


def lrps_graphes(observees, alpha, graine=0):
    """Renvoie {'lrps_ges': adj, 'lrps_pc': adj} et des informations (rang, reglages)."""
    noms = list(observees.columns)
    X = standardize(observees)
    S, _, rang, reglages = lrps(X)
    C = _covariance_deconfondue(S)
    with contextlib.redirect_stdout(io.StringIO()):
        resultat_ges = ges(None, score_func="local_score_BIC", cov=C, n=len(X), node_names=noms)
    adj_ges = causallearn_to_adjacency(resultat_ges["G"].graph, noms)
    G_pc = pc(_donnees_de_covariance(X, C), alpha, "fisherz", show_progress=False).G.graph
    adj_pc = causallearn_to_adjacency(G_pc, noms)
    return {"lrps_ges": adj_ges, "lrps_pc": adj_pc}, {"lrps_rang": rang, **reglages}
