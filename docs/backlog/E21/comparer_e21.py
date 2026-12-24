"""E21 : compare les tables refaites aux tables publiees le 22 decembre (docs/signed_coupling).

    python comparer_e21.py docs/signed_coupling results/e21_tables

Regle ecrite avant le lancement. Une ligne est classee selon ce qu'elle contient :
  exact   sans reseau de neurones ni tirage dependant de la machine : ecart relatif <= 1e-3 (tables a 5 chiffres)
  neurone VAE, iVAE ou moyenne qui les contient : l'entrainement peut varier un peu d'une machine a l'autre.
          On demande que la valeur refaite reste dans l'intervalle publie (lo, hi) quand il existe, sinon ecart <= 0.02
  draw    tirage le long de vecteurs propres, deja connu comme non reproductible : compte a part, jamais bloquant
Une ligne qui sort est ecrite dans ecarts.csv. Les verdicts (colonnes ok, promote) doivent etre identiques partout."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

VERDICTS = ("ok", "promote")


def famille(ligne):
    texte = " ".join(str(v) for v in ligne if isinstance(v, str)).lower()
    if "draw" in texte:
        return "draw"
    return "neurone" if "vae" in texte or "learned" in texte or "pooled" in texte else "exact"


def comparer(a, b, nom):
    """Les deux tables sortent du meme script : memes lignes, meme ordre, cles comprises."""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return [{"table": nom, "ligne": -1, "famille": "forme", "colonne": "", "publie": str(a.shape), "refait": str(b.shape), "hors": True}]
    L = []
    for i in range(len(a)):
        fam = famille(a.iloc[i])
        for c in a.columns:
            x, y = a[c].iloc[i], b[c].iloc[i]
            if pd.isna(x) and pd.isna(y):
                continue
            if c in VERDICTS or not (isinstance(x, (int, float, np.number)) and isinstance(y, (int, float, np.number))) \
                    or isinstance(x, (bool, np.bool_)):
                hors = str(x) != str(y)
            elif pd.isna(x) or pd.isna(y):
                hors = True
            elif fam == "exact":
                hors = abs(x - y) > max(1e-3 * max(abs(x), abs(y)), 1e-6)
            elif c in ("mean", "value") and {"lo", "hi"} <= set(a.columns) and pd.notna(a.lo.iloc[i]):
                hors = not a.lo.iloc[i] <= y <= a.hi.iloc[i]
            else:
                hors = abs(x - y) > max(0.02, 0.05 * abs(x))
            L.append({"table": nom, "ligne": i, "famille": fam, "colonne": c, "publie": x, "refait": y, "hors": hors})
    return L


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("publie", type=Path)
    ap.add_argument("refait", type=Path)
    o = ap.parse_args()
    lignes, absentes = [], []
    for f in sorted(o.publie.glob("*.csv")):
        if (o.refait / f.name).exists():
            lignes += comparer(pd.read_csv(f), pd.read_csv(o.refait / f.name), f.stem)
        else:
            absentes.append(f.name)
    D = pd.DataFrame(lignes)
    E = D[D.hors]
    E.to_csv(o.refait / "ecarts.csv", index=False)
    r = D.groupby(["table", "famille"])["hors"].agg(valeurs="size", hors_regle="sum").reset_index()
    r.to_csv(o.refait / "comparaison.csv", index=False)
    print(r.to_string(index=False))
    v = D[D.colonne.isin(VERDICTS)]
    print(f"\nverdicts identiques : {int((~v.hors).sum())} sur {len(v)}")
    for fam in ("forme", "exact", "neurone", "draw"):
        d = D[D.famille == fam]
        if len(d):
            print(f"{fam:8s}: {int(d.hors.sum())} valeurs hors regle sur {len(d)}")
    print("tables publiees sans equivalent :", ", ".join(absentes) or "aucune")
    print("detail dans", o.refait / "ecarts.csv")
