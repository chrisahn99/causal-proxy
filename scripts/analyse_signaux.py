"""Signaux de fiabilite calculables sans le vrai graphe, et leur lien avec la qualite.

Pour chaque run VAE/iVAE d'un fichier evaluation.csv (produit par evaluate_corpus.py),
on calcule des signaux qui n'utilisent PAS la verite :
  eta2_u_choisi  : part de la variance des latents expliquee par le u utilise
  eta2_env       : la meme chose avec le vrai environnement (colonne env)
  hetero_u       : a quel point la variance des latents change entre groupes de u
  k_sur_p        : nombre de latents / nombre de variables observees
  stabilite      : similarite moyenne (Jaccard) des squelettes entre graines
                   d'une meme configuration
puis on mesure leur correlation de Spearman avec la qualite reelle :
  mcc_hidden (latents / vrai H), skel_f1, spurious_rate.

Attention : eta2 est en partie circulaire, car l'a priori de l'iVAE pousse les latents
a dependre de u. Comparer avec le regime "none" (u independant de H) pour le verifier.

Necessite save_latents: true dans la grille (fichiers latents.npz).

Usage :
  python scripts/analyse_signaux.py --corpus results/graph_corpus_env_u
"""
import argparse
import ast
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RACINES = ["data/environments", "data/masked", "data/external"]
SIGNAUX = ["eta2_u_choisi", "eta2_env", "hetero_u", "k_sur_p", "stabilite"]
CIBLES = ["mcc_hidden", "skel_f1", "spurious_rate"]
CLES_CONFIG = ["dataset_id", "aux_strategy", "latent_strategy", "ivae", "ivae_preset", "alpha"]


def trouver_dossier(nom, racines):
    for racine in racines:
        dossier = Path(racine) / nom
        if (dossier / "data.csv").exists():
            return dossier
    raise FileNotFoundError(f"donnees introuvables pour {nom}")


def resoudre_run(run_dir, corpus):
    chemin = Path(run_dir)
    for candidat in (chemin, corpus / chemin, corpus / "graphs" / chemin):
        if (candidat / "adjacency.csv").exists():
            return candidat
    raise FileNotFoundError(f"run introuvable : {run_dir}")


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


def colonnes_u(valeur):
    """aux_columns du registre : "['env']", "env", "env+x" ou vide."""
    if valeur is None or (isinstance(valeur, float) and np.isnan(valeur)):
        return []
    texte = str(valeur).strip()
    if texte in ("", "[]", "none", "None"):
        return []
    try:
        lu = ast.literal_eval(texte)
        if isinstance(lu, (list, tuple)):
            return [str(c) for c in lu]
    except (ValueError, SyntaxError):
        pass
    return [c.strip(" '\"") for c in texte.replace("+", ",").split(",") if c.strip(" '\"")]


def groupes_de(donnees, colonnes):
    colonnes = [c for c in colonnes if c in donnees]
    if not colonnes:
        return None
    return donnees[colonnes].astype(str).agg("|".join, axis=1).to_numpy()


def eta2(z, groupes):
    """Part de variance de chaque latent expliquee par les groupes, moyennee sur les latents."""
    if groupes is None:
        return np.nan
    parts = []
    for j in range(z.shape[1]):
        colonne = z[:, j]
        totale = colonne.var()
        if totale == 0:
            continue
        moyennes = pd.Series(colonne).groupby(groupes).transform("mean").to_numpy()
        parts.append(moyennes.var() / totale)
    return float(np.mean(parts)) if parts else np.nan


def heteroscedasticite(z, groupes):
    """log(variance max / variance min) entre groupes, moyenne sur les latents."""
    if groupes is None:
        return np.nan
    valeurs = []
    for j in range(z.shape[1]):
        variances = pd.Series(z[:, j]).groupby(groupes).var().dropna()
        variances = variances[variances > 0]
        if len(variances) >= 2:
            valeurs.append(np.log(variances.max() / variances.min()))
    return float(np.mean(valeurs)) if valeurs else np.nan


def squelette(dossier_run, observees):
    adj = pd.read_csv(dossier_run / "adjacency.csv", index_col=0)
    adj.index = adj.index.astype(str)
    adj.columns = adj.columns.astype(str)
    adj = adj.loc[observees, observees].to_numpy()
    return {frozenset((observees[i], observees[j]))
            for i in range(len(observees)) for j in range(i + 1, len(observees))
            if adj[i, j] or adj[j, i]}


def jaccard(a, b):
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--racines", nargs="+", default=RACINES)
    args = parser.parse_args()
    corpus = Path(args.corpus)

    resultats = pd.read_csv(corpus / "evaluation.csv")
    runs = resultats[resultats["method"].isin(["vae_augmented", "ivae_augmented"])].copy()
    if runs.empty:
        raise SystemExit("aucun run VAE/iVAE dans evaluation.csv")

    cache, lignes, squelettes = {}, [], {}
    for index, run in runs.iterrows():
        nom = run["dataset"]
        if nom not in cache:
            dossier = trouver_dossier(nom, args.racines)
            donnees = pd.read_csv(dossier / "data.csv")
            observees = list(pd.read_csv(dossier / "truth_adjacency.csv", index_col=0).columns.astype(str))
            cache[nom] = (donnees, observees)
        donnees, observees = cache[nom]
        dossier_run = resoudre_run(run["run_dir"], corpus)
        squelettes[index] = squelette(dossier_run, observees)

        signal = {"index": index, "k_sur_p": np.nan, "eta2_u_choisi": np.nan,
                  "eta2_env": np.nan, "hetero_u": np.nan}
        z = charger_latents(dossier_run, len(donnees))
        if z is not None:
            u_choisi = groupes_de(donnees, colonnes_u(run.get("aux_columns")))
            signal.update({
                "k_sur_p": z.shape[1] / len(observees),
                "eta2_u_choisi": eta2(z, u_choisi),
                "eta2_env": eta2(z, groupes_de(donnees, ["env"])),
                "hetero_u": heteroscedasticite(z, u_choisi),
            })
        lignes.append(signal)

    signaux = pd.DataFrame(lignes).set_index("index")
    runs = runs.join(signaux)

    # Stabilite : meme configuration, graines differentes
    cles = [c for c in CLES_CONFIG if c in runs]
    runs["stabilite"] = np.nan
    for _, groupe in runs.groupby(cles, dropna=False):
        if len(groupe) < 2:
            continue
        paires = [jaccard(squelettes[a], squelettes[b])
                  for a, b in itertools.combinations(groupe.index, 2)]
        runs.loc[groupe.index, "stabilite"] = float(np.mean(paires))

    runs.to_csv(corpus / "signaux.csv", index=False)

    # Correlations signal / qualite, globalement et par regime
    sous_ensembles = [("tous", runs)]
    if "regime" in runs and runs["regime"].notna().any():
        sous_ensembles += [(f"regime {r}", g) for r, g in runs.groupby("regime")]
    correlations = []
    for nom_sous, sous in sous_ensembles:
        for signal in SIGNAUX:
            for cible in CIBLES:
                if signal not in sous or cible not in sous:
                    continue
                paires = sous[[signal, cible]].dropna()
                if len(paires) < 5 or paires[signal].nunique() < 2 or paires[cible].nunique() < 2:
                    continue
                rho, pval = spearmanr(paires[signal], paires[cible])
                correlations.append({"sous_ensemble": nom_sous, "signal": signal, "cible": cible,
                                     "rho": round(rho, 2), "p_valeur": round(pval, 4), "n": len(paires)})
    correlations = pd.DataFrame(correlations)
    correlations.to_csv(corpus / "correlations_signaux.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"ecrit : {corpus / 'signaux.csv'} et {corpus / 'correlations_signaux.csv'}\n")
    if correlations.empty:
        print("pas assez de donnees pour calculer des correlations")
        return
    tableau = correlations.pivot_table(index=["sous_ensemble", "signal"], columns="cible", values="rho")
    print("Correlation de Spearman entre signaux et qualite reelle")
    print("(mcc et f1 : positif = bon signal ; spurious_rate : negatif = bon signal)\n")
    print(tableau.round(2))


if __name__ == "__main__":
    main()
