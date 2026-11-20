"""Compare des variantes de l'iVAE sur les jeux multi-environnements (experience 3).

Pour chaque jeu de data/environments, chaque variante et chaque graine :
  - entrainement du modele (ivae_ameliore.py), u = colonne env ;
  - MCC entre les latents de confusion et le vrai H (mcc_conf), et entre tous les
    latents et H (mcc_tous : l'information est-elle quelque part dans les latents ?) ;
  - graphe "augmente" : PC sur [latents de confusion, X], latents dans un tier anterieur ;
  - graphe "hybride" : on part du graphe de PC seul et on ne retire une arete que si
    PC augmente l'a retiree ET que les deux variables sont enfants d'un meme latent.

References calculees une fois par jeu : PC seul, PC sur [u, X], oracle PC sur [H, X].

Variantes (VARIANTES ci-dessous) :
  vae                       : sans u, 2 latents
  ivae                      : 2 latents de confusion (equivalent du pipeline actuel)
  ivae_long                 : idem, entrainement long avec rechauffement du KL
  ivae_libres               : 2 latents de confusion + 4 latents libres
  ivae_libres_parcimonieux  : idem + decodeur a portes parcimonieuses

Attention : k_conf = 2 est le vrai nombre de confondeurs. C'est volontaire pour
isoler l'effet du modele ; le choix de k_conf se teste a part.

Usage :
  python scripts/experience_ivae_ameliore.py
  python scripts/experience_ivae_ameliore.py --variantes ivae ivae_libres --graines 0 1 --filtre env10_meanvar
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from causallearn.graph.GraphNode import GraphNode
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_corpus import (DatasetInfo, causallearn_to_adjacency,  # noqa: E402
                             mean_corr_coef, score, standardize)
from ivae_ameliore import ConfigIVAE, encoder, entrainer  # noqa: E402

VARIANTES = {
    "vae": dict(k_conf=0, k_libre=2, avec_u=False),
    "ivae": dict(k_conf=2, k_libre=0),
    "ivae_long": dict(k_conf=2, k_libre=0, epoques=800, rechauffe=0.3, patience=100),
    "ivae_libres": dict(k_conf=2, k_libre=4, rechauffe=0.3),
    "ivae_libres_parcimonieux": dict(k_conf=2, k_libre=4, rechauffe=0.3, portes=True, l1_portes=0.05),
}
MESURES = ["mcc_conf", "mcc_tous", "spurious_rate", "skel_recall", "skel_precision", "skel_f1"]


def pc_avec_tiers(observees, avant, alpha):
    """PC sur [avant, observees], 'avant' dans un tier anterieur. Renvoie la matrice complete."""
    donnees = pd.concat([avant.reset_index(drop=True), observees.reset_index(drop=True)], axis=1)
    noms = list(donnees.columns)
    connaissance = BackgroundKnowledge()
    for i in range(len(noms)):
        connaissance.add_node_to_tier(GraphNode(f"X{i + 1}"), 0 if i < avant.shape[1] else 1)
    G = pc(standardize(donnees), alpha, "fisherz", background_knowledge=connaissance,
           show_progress=False).G.graph
    return causallearn_to_adjacency(G, noms)


def pc_seul(observees, alpha):
    G = pc(standardize(observees), alpha, "fisherz", show_progress=False).G.graph
    return causallearn_to_adjacency(G, list(observees.columns))


def graphe_hybride(adj_pc, adj_complet, latents, observees):
    """Garde le graphe de PC seul, sauf les aretes retirees par PC augmente entre
    deux variables qui sont toutes deux enfants d'un meme latent."""
    hybride = adj_pc.copy()
    augmente = adj_complet.loc[observees, observees]
    enfants = {l: {x for x in observees if adj_complet.loc[l, x] or adj_complet.loc[x, l]}
               for l in latents}
    for i, a in enumerate(observees):
        for b in observees[i + 1:]:
            dans_pc = adj_pc.loc[a, b] or adj_pc.loc[b, a]
            dans_aug = augmente.loc[a, b] or augmente.loc[b, a]
            meme_latent = any(a in e and b in e for e in enfants.values())
            if dans_pc and not dans_aug and meme_latent:
                hybride.loc[a, b] = hybride.loc[b, a] = 0
    return hybride


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--racine", default="data/environments")
    parser.add_argument("--variantes", nargs="+", default=list(VARIANTES))
    parser.add_argument("--graines", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--filtre", default="", help="expression reguliere sur le nom des jeux")
    parser.add_argument("--sortie", default="results/ivae_ameliore.csv")
    args = parser.parse_args()

    dossiers = sorted(d for d in Path(args.racine).iterdir()
                      if (d / "hidden.csv").exists() and re.search(args.filtre, d.name))
    if not dossiers:
        raise SystemExit(f"aucun jeu dans {args.racine} (filtre '{args.filtre}')")
    lignes = []

    for dossier in dossiers:
        ds = DatasetInfo(dossier)
        donnees = pd.read_csv(dossier / "data.csv")
        observees = list(ds.truth.columns)
        X = standardize(ds.observed)
        u_brut = pd.get_dummies(donnees["env"].astype(str), dtype=float)
        H = ds.hidden.to_numpy()
        tags = {"jeu": dossier.name, "dag": "sans" if "_nodag" in dossier.name else "avec", **ds.tags()}

        adj_pc = pc_seul(ds.observed, args.alpha)
        lignes.append({**tags, "methode": "pc_seul", **score(adj_pc, ds.truth, ds.pairs)})
        adj_u = pc_avec_tiers(ds.observed, u_brut.iloc[:, 1:].add_prefix("u_"), args.alpha)
        lignes.append({**tags, "methode": "pc_avec_u",
                       **score(adj_u.loc[observees, observees], ds.truth, ds.pairs)})
        adj_oracle = pc_avec_tiers(ds.observed, ds.hidden.add_prefix("vrai_"), args.alpha)
        lignes.append({**tags, "methode": "oracle", "mcc_conf": 1.0, "mcc_tous": 1.0,
                       **score(adj_oracle.loc[observees, observees], ds.truth, ds.pairs)})

        for nom in args.variantes:
            reglages = dict(VARIANTES[nom])
            avec_u = reglages.pop("avec_u", True)
            U = u_brut.to_numpy() if avec_u else np.zeros((len(X), 0))
            for graine in args.graines:
                debut = time.time()
                cfg = ConfigIVAE(graine=graine, **reglages)
                modele, elbo_val = entrainer(X, U, cfg)
                Z = encoder(modele, X, U)
                k_pc = cfg.k_conf if cfg.k_conf > 0 else Z.shape[1]
                Z_pc = Z[:, :k_pc]
                latents = pd.DataFrame(Z_pc, columns=[f"z{i + 1}" for i in range(k_pc)])
                adj_complet = pc_avec_tiers(ds.observed, latents, args.alpha)
                commun = {**tags, "variante": nom, "graine": graine, "elbo_val": elbo_val,
                          "mcc_conf": mean_corr_coef(H, Z_pc), "mcc_tous": mean_corr_coef(H, Z),
                          "secondes": round(time.time() - debut, 1)}
                lignes.append({**commun, "methode": "augmente",
                               **score(adj_complet.loc[observees, observees], ds.truth, ds.pairs)})
                hybride = graphe_hybride(adj_pc, adj_complet, list(latents.columns), observees)
                lignes.append({**commun, "methode": "hybride", **score(hybride, ds.truth, ds.pairs)})
                print(f"{dossier.name} | {nom} | graine {graine} | "
                      f"mcc_conf {commun['mcc_conf']:.2f} | {commun['secondes']} s")

    resultats = pd.DataFrame(lignes)
    sortie = Path(args.sortie)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    resultats.to_csv(sortie, index=False)
    print(f"\necrit : {sortie} ({len(resultats)} lignes)\n")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 300)
    pd.set_option("display.max_columns", 20)
    resultats["variante"] = resultats["variante"].fillna("-")
    mesures = [m for m in MESURES if m in resultats]
    print("=== moyenne sur tous les jeux ===")
    print(resultats.groupby(["methode", "variante"])[mesures].mean().round(2), "\n")
    if "regime" in resultats:
        print("=== par regime et nombre d'environnements ===")
        print(resultats.groupby(["dag", "regime", "n_envs", "methode", "variante"])[mesures].mean().round(2))


if __name__ == "__main__":
    main()
