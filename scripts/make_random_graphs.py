"""Graphes aleatoires (Erdos-Renyi) plus grands que G02, pour l'etape 1.

Les graphes G02 n'ont que 10 variables : trop peu pour une confusion "dense" au sens de
Frot, Nandy, Maathuis (2019), dont les simulations utilisent 50 variables, et trop peu
de paires confondues pour estimer un taux de liens parasites.

Ecrit <sortie>/ER_p<p>_<k>/truth_adjacency.csv (degre 2, nom historique) ou
<sortie>/ER_p<p>_d<degre>_<k>/truth_adjacency.csv pour un autre degre
(convention A[i, j] = 1 : i -> j),
utilisable ensuite par make_environment_datasets.py --graphs "ER_p30_*".

Usage :
  python scripts/make_random_graphs.py --p 30 --degre 2 --n-graphes 5
  python scripts/make_random_graphs.py --p 30 --degre 4 --n-graphes 5   # ER_p30_d4_01 ...
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sortie", default="data/external")
    parser.add_argument("--p", type=int, default=30)
    parser.add_argument("--degre", type=float, default=2.0, help="degre moyen (parents + enfants)")
    parser.add_argument("--n-graphes", type=int, default=5)
    parser.add_argument("--graine", type=int, default=0)
    args = parser.parse_args()

    proba = args.degre / (args.p - 1)
    for k in range(1, args.n_graphes + 1):
        rng = np.random.default_rng([args.graine, args.p, k])
        A = np.triu((rng.random((args.p, args.p)) < proba).astype(int), 1)
        ordre = rng.permutation(args.p)
        A = A[np.ix_(ordre, ordre)]
        noms = [f"V{i + 1}" for i in range(args.p)]
        suffixe = "" if args.degre == 2 else f"d{args.degre:g}_"
        dossier = Path(args.sortie) / f"ER_p{args.p}_{suffixe}{k:02d}"
        dossier.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(A, index=noms, columns=noms).to_csv(dossier / "truth_adjacency.csv")
        print(f"{dossier} : {int(A.sum())} aretes")


if __name__ == "__main__":
    main()
