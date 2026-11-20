"""Comparaison PC / GES sur un corpus deja calcule, sans modifier le pipeline.

Pour chaque jeu du corpus :
  ges_observed  : GES sur les variables observees seules
Pour chaque run VAE/iVAE dont les latents ont ete sauvegardes (save_latents: true) :
  ges_augmented : GES sur [latents, variables observees], puis graphe restreint
                  aux variables observees

GES (causal-learn, score BIC) ne gere pas les tiers : les latents peuvent donc
recevoir des fleches venant des variables. La comparaison avec PC (avec tiers)
n'est pas parfaitement equitable sur ce point.

Usage :
  python scripts/evaluer_ges.py --corpus results/graph_corpus_env_u --graines 0
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from causallearn.search.ScoreBased.GES import ges

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_corpus import (DEFAULT_ROOTS, DatasetInfo, causallearn_to_adjacency,  # noqa: E402
                             find_folder, resolve_run_dir, score, standardize)

MESURES = ["skel_precision", "skel_recall", "skel_f1", "orient_accuracy", "spurious_rate"]


def graphe_ges(tableau):
    resultat = ges(standardize(tableau), score_func="local_score_BIC")
    return causallearn_to_adjacency(resultat["G"].graph, list(tableau.columns))


def charger_latents(dossier_run, n_lignes):
    fichier = dossier_run / "latents.npz"
    if not fichier.exists():
        return None
    archive = np.load(fichier, allow_pickle=True)
    for cle in archive.files:
        z = archive[cle]
        if z.ndim == 2 and z.shape[0] == n_lignes:
            return z
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--racines", nargs="+", default=DEFAULT_ROOTS)
    parser.add_argument("--graines", type=int, nargs="+", default=[0],
                        help="graines a traiter (GES est plus lent que PC)")
    args = parser.parse_args()
    corpus = Path(args.corpus)

    registre = pd.read_csv(corpus / "ledger.csv")
    registre = registre[registre["status"] == "ok"]
    if "seed" in registre:
        registre = registre[registre["seed"].isin(args.graines)]

    jeux, lignes = {}, []

    def jeu(dataset_id):
        nom = dataset_id.rsplit("-", 1)[0]
        if nom not in jeux:
            jeux[nom] = DatasetInfo(find_folder(nom, args.racines))
            ds = jeux[nom]
            lignes.append({"dataset_id": dataset_id, "dataset": nom, "method": "ges_observed",
                           **ds.tags(), **score(graphe_ges(ds.observed), ds.truth, ds.pairs)})
            print(f"{nom} : GES sur X fait")
        return nom, jeux[nom]

    for _, run in registre.iterrows():
        nom, ds = jeu(run["dataset_id"])
        z = charger_latents(resolve_run_dir(run["run_dir"], corpus), len(ds.observed))
        if z is None:
            continue
        latents = pd.DataFrame(z, columns=[f"z{i + 1}" for i in range(z.shape[1])])
        complet = pd.concat([latents, ds.observed.reset_index(drop=True)], axis=1)
        observees = list(ds.observed.columns)
        predit = graphe_ges(complet).loc[observees, observees]
        methode = "ges_vae_augmented" if run["aux_strategy"] == "none" else "ges_ivae_augmented"
        lignes.append({**run.to_dict(), "dataset": nom, "method": methode, **ds.tags(),
                       **score(predit, ds.truth, ds.pairs)})

    resultats = pd.DataFrame(lignes)
    sortie = corpus / "evaluation_ges.csv"
    resultats.to_csv(sortie, index=False)
    print(f"\necrit : {sortie} ({len(resultats)} lignes)\n")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    mesures = [m for m in MESURES if m in resultats and resultats[m].notna().any()]
    groupes = ["experiment", "method"] if "experiment" in resultats else ["method"]
    print(resultats.groupby(groupes)[mesures].mean().round(2))
    print("\nA comparer avec evaluation.csv (memes jeux, PC) : pc_observed et vae/ivae_augmented.")


if __name__ == "__main__":
    main()
