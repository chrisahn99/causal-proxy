"""RQ1, sous-questions 1.2 et 1.3 : prediction du taux de faux liens par la confusion residuelle.

Pour chaque monde (memes reglages que la config RQ1) et chaque proxy bruite de qualite R2(H | z) :
  1. on genere le monde avec beaucoup de lignes (--n-pop), ce qui donne les correlations
     partielles "de population" ;
  2. pour chaque paire confondue (a, b) sans lien direct, on calcule la correlation partielle
     residuelle rho_res sachant le proxy z, dans deux cas :
       - S vide     : rho(Xa, Xb | z)
       - S parents  : rho(Xa, Xb | z, Pa(b)), ou b n'est pas un ancetre de a. Avec le vrai H a la
                      place de z, cet ensemble separe la paire (propriete de Markov locale) : c'est
                      l'ensemble que PC doit trouver pour retirer l'arete.
       - S freres   : Pa(b) complete jusqu'a max_k variables par d'autres enfants des memes
                      confondeurs, non descendants de a ni de b. Ces "freres" sont des proxys
                      supplementaires de H, et PC peut les utiliser car la confusion les rend
                      adjacents. C'est la prediction la plus proche de ce que fait PC.
     (Conditionner sur toutes les autres variables ne donne pas une borne : les enfants communs
     sont des collisionneurs et creent de la dependance.)
  3. on en deduit la puissance du test de Fisher a la taille N :
       P(rejet) = Phi(sqrt(N - |S| - 3) |atanh rho| - z_{alpha/2}) + Phi(-sqrt(...) |atanh rho| - z_{alpha/2})
     et donc la part attendue de paires confondues reliees a tort.

PC ne relie la paire que si la dependance resiste a tous les ensembles qu'il teste : la
probabilite de lien est donc au plus la plus petite des puissances (pred_min, sur S vide,
S parents et S freres). C'est la prediction a comparer a l'observe ; elle reste une borne haute,
car PC teste encore d'autres ensembles.

Formule de reference (un seul confondeur, S vide, X = lambda H + e, Var(H) = Var(e) = 1,
s = lambda^2) : rho_res = s (1 - R2) / (1 + s (1 - R2)).

Usage :
  python scripts/rq1_prediction.py
  python scripts/rq1_prediction.py --runs results/proxy/rq1_residual_confounding/runs.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from cei_ivae.proxy import ProxyDataConfig, ProxySpec, build_proxy, make_dataset


def descendants(D, j):
    """Descendants de j dans le DAG D."""
    return ancetres(D.T, j)


def ancetres(D, j):
    """Ancetres de j dans le DAG d'adjacence D (D[i, j] = 1 : i -> j)."""
    vus, pile = set(), [j]
    while pile:
        k = pile.pop()
        for i in np.flatnonzero(D[:, k]):
            if i not in vus:
                vus.add(int(i))
                pile.append(int(i))
    return vus


def correlation_partielle(a, b, W):
    """Correlation entre les residus de a et de b regresses (avec constante) sur W."""
    W = np.column_stack([np.ones(len(a)), W])
    coef = np.linalg.lstsq(W, np.column_stack([a, b]), rcond=None)[0]
    r = np.column_stack([a, b]) - W @ coef
    return float(np.corrcoef(r[:, 0], r[:, 1])[0, 1])


def puissance(rho, n, taille_s, alpha):
    z_seuil = norm.ppf(1 - alpha / 2)
    stat = np.sqrt(max(n - taille_s - 3, 1)) * np.abs(np.arctanh(np.clip(rho, -0.999999, 0.999999)))
    return norm.cdf(stat - z_seuil) + norm.cdf(-stat - z_seuil)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-observed", type=int, nargs="+", default=[30])
    parser.add_argument("--hidden-children", type=int, nargs="+", default=[2, 5, 15])
    parser.add_argument("--r2", type=float, nargs="+", default=[0.8, 0.9, 0.95, 0.98])
    parser.add_argument("--n", type=int, nargs="+", default=[1000, 2000, 5000, 10000, 20000])
    parser.add_argument("--alpha", type=float, nargs="+", default=[0.01, 0.001])
    parser.add_argument("--graines", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--n-pop", type=int, default=100000)
    parser.add_argument("--max-k", type=int, default=3, help="taille maximale de S, comme dans PC")
    parser.add_argument("--runs", default=None, help="runs.csv a comparer a la prediction")
    parser.add_argument("--sortie", default="results/proxy/rq1_prediction.csv")
    args = parser.parse_args()

    lignes, paires = [], []
    for d in args.n_observed:
        for c in args.hidden_children:
            if c > d:
                continue
            for graine in args.graines:
                ds = make_dataset(ProxyDataConfig(n_observed=d, hidden_children=c, n_samples=args.n_pop),
                                  seed=graine)
                # paires confondues sans lien direct : la meme definition que la metrique
                # frac_confounded_pairs_linked (truth.confounded)
                B = np.triu(np.asarray(ds.truth.confounded) != 0, 1)
                couples = list(zip(*np.nonzero(B)))
                D = (np.asarray(ds.truth.D) != 0).astype(int)
                enfants_h = np.asarray(ds.truth.hidden_children) != 0      # (q, d)
                for r2 in args.r2:
                    prox = build_proxy(ProxySpec(kind="noisy_oracle", r2=r2), ds.X, ds.U, ds.H, seed=graine)
                    for a, b in couples:
                        z = prox.get(prox.pair_key(int(a), int(b)))
                        a, b = int(a), int(b)
                        if b in ancetres(D, a):      # b ne doit pas etre un ancetre de a
                            a, b = b, a
                        parents = [int(i) for i in np.flatnonzero(D[:, b]) if i != a]
                        partages = np.flatnonzero(enfants_h[:, a] & enfants_h[:, b])
                        desc = descendants(D, a) | descendants(D, b)
                        freres = [int(j) for j in np.flatnonzero(enfants_h[partages].any(axis=0))
                                  if j not in (a, b) and j not in desc and j not in parents]
                        s_freres = (parents + freres)[:max(args.max_k, len(parents))]
                        rho_vide = correlation_partielle(ds.X[:, a], ds.X[:, b], z)
                        rho_freres = correlation_partielle(ds.X[:, a], ds.X[:, b],
                                                           np.column_stack([z, ds.X[:, s_freres]]) if s_freres else z)
                        rho_par = correlation_partielle(ds.X[:, a], ds.X[:, b],
                                                        np.column_stack([z] + [ds.X[:, parents]] if parents else [z]))
                        paires.append({"n_observed": d, "hidden_children": c, "graine": graine, "r2_target": r2,
                                       "a": a, "b": b, "rho_s_vide": rho_vide, "rho_s_parents": rho_par,
                                       "taille_s_parents": len(parents), "rho_s_freres": rho_freres,
                                       "taille_s_freres": len(s_freres)})
                print(f"d={d} enfants={c} graine={graine} : {len(couples)} paires confondues", flush=True)

    paires = pd.DataFrame(paires)
    for alpha in args.alpha:
        for n in args.n:
            p_vide = puissance(paires["rho_s_vide"].to_numpy(), n, 0, alpha)
            p_par = np.array([puissance(r, n, t, alpha) for r, t in
                              zip(paires["rho_s_parents"], paires["taille_s_parents"])])
            p_fr = np.array([puissance(r, n, t, alpha) for r, t in
                             zip(paires["rho_s_freres"], paires["taille_s_freres"])])
            tmp = paires.assign(pred_s_vide=p_vide, pred_s_parents=p_par, pred_s_freres=p_fr,
                                pred_min=np.minimum(np.minimum(p_vide, p_par), p_fr), n_samples=n, alpha=alpha)
            lignes.append(tmp.groupby(["n_observed", "hidden_children", "r2_target", "n_samples", "alpha"],
                                      as_index=False)[["pred_min", "pred_s_freres", "pred_s_parents", "pred_s_vide",
                                                       "rho_s_freres", "rho_s_parents", "rho_s_vide"]]
                          .agg(lambda s: float(np.mean(np.abs(s)))))
    pred = pd.concat(lignes, ignore_index=True)
    sortie = Path(args.sortie)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(sortie, index=False)
    paires.to_csv(sortie.with_name(sortie.stem + "_paires.csv"), index=False)
    print(f"\necrit : {sortie}")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
    cles = ["alpha", "hidden_children", "r2_target", "n_samples"]
    resume = pred.groupby(cles)[["pred_min", "pred_s_parents", "pred_s_vide"]].mean().round(3)
    if args.runs:
        runs = pd.read_csv(args.runs)
        obs = (runs[(runs.kind == "noisy_oracle") & (runs.learner == "pc_always")]
               .groupby(cles)["frac_confounded_pairs_linked"].mean().round(3))
        resume = resume.join(obs.rename("observe"))
    print("\nPart des paires confondues reliees a tort : prediction (S parents, S vide) et observe")
    print(resume)


if __name__ == "__main__":
    main()
