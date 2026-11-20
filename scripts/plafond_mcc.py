"""Plafond de MCC : meilleure correlation atteignable entre H et une fonction de (x, u).

Pour chaque jeu simule, on predit chaque facteur cache H_k a partir des variables
observees et de u (regression lineaire, validation croisee). La correlation entre
H_k et sa prediction est une borne superieure approximative de la MCC qu'un
encodeur peut atteindre (exacte dans le cas lineaire gaussien).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_predict

lignes = []
for dossier in sorted(Path("data/environments").iterdir()):
    if not (dossier / "hidden.csv").exists():
        continue
    infos = json.loads((dossier / "confounding.json").read_text(encoding="utf-8"))
    donnees = pd.read_csv(dossier / "data.csv")
    observees = list(pd.read_csv(dossier / "truth_adjacency.csv", index_col=0).columns)
    entrees = pd.concat([donnees[observees], pd.get_dummies(donnees["env"], dtype=float)], axis=1).to_numpy()
    caches = pd.read_csv(dossier / "hidden.csv")
    correlations = []
    for colonne in caches.columns:
        cible = caches[colonne].to_numpy()
        prediction = cross_val_predict(LinearRegression(), entrees, cible, cv=5)
        correlations.append(abs(np.corrcoef(cible, prediction)[0, 1]))
    lignes.append({"regime": infos["regime"], "n_envs": infos["n_envs"],
                   "jeu": infos["source_dataset"], "plafond_mcc": np.mean(correlations)})

plafonds = pd.DataFrame(lignes)
print(plafonds.groupby(["regime", "n_envs"])["plafond_mcc"].mean().round(2))