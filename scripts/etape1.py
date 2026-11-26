"""Etape 1 : dans quels regimes l'iVAE ameliore-t-il le graphe de PC ?

Chaque jeu de --racine (cree par make_environment_datasets.py) donne des taches :
  references (une par jeu) :
    pc_seul, fci, lrps_ges, lrps_pc (Frot et al. 2019), ges_seul (option --avec-ges :
    GES de causal-learn peut prendre plus d'une heure sur 30 variables confondues),
    oracle (PC sur [H, X]), oracle_residus (PC sur les residus de X regresse sur H),
    et pour chaque candidat u : pc_avec_u, fci_avec_u (u comme variable de contexte)
  vae   (une par jeu et graine) : VAE sans u, graphes "augmente", "hybride" et "residus"
        (residus = PC sur X apres regression lineaire sur les latents)

Jeux a confusion non lineaire (confounding = nonlinear, etape 1b) : on ajoute
  oracle_residus_nl et residus_nl = PC sur X apres regression NON lineaire (ridge a noyau
  gaussien, predictions hors echantillon) sur H ou sur les latents.

Pourquoi "residus" : en confusion dense (un H sur beaucoup de variables), PC sur [H, X]
supprime a tort des aretes H - x (les autres enfants de H "expliquent" H) et ne peut plus
conditionner sur H ; meme avec le vrai H, le rappel tombe vers 0.4, alors que PC sur les
residus retrouve le graphe. Le probleme touche aussi PC sur [z, X].
  ivae  (une par jeu, candidat u, variante et graine) : idem avec u

Les taches sont groupees en paquets (--taille-paquet). Un paquet = une tache SLURM
(job array) ; chaque paquet ecrit son propre CSV dans <sortie>/parts/, et un paquet
deja fait est saute (on peut relancer sans tout refaire).

Usage :
  python scripts/etape1.py --racine data/etape1 --lister                 # nombre de paquets
  python scripts/etape1.py --racine data/etape1 --paquet 0               # un paquet
  python scripts/etape1.py --racine data/etape1 --local                  # tout, a la suite
  python scripts/etape1.py --racine data/etape1 --fusion                 # fusion + tableaux
Sur Ruche, le numero de paquet est lu dans SLURM_ARRAY_TASK_ID (voir ruche/etape1.sbatch).
"""
import argparse
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_corpus import DatasetInfo, mean_corr_coef, score, standardize  # noqa: E402
from experience_ivae_ameliore import VARIANTES, graphe_hybride, pc_avec_tiers, pc_seul  # noqa: E402
from references_confusion import fci_graphe, lrps_graphes  # noqa: E402

MESURES = ["skel_f1", "skel_precision", "skel_recall", "spurious_rate", "orient_accuracy", "mcc_conf"]
CLES_TAGS = ["source_dataset", "regime", "n_envs", "mechanism", "fanout", "fanout_frac", "confounding"]


# ---------- liste des taches ----------

def jeux(racine, filtre):
    dossiers = sorted(d for d in Path(racine).iterdir()
                      if (d / "hidden.csv").exists() and re.search(filtre, d.name))
    if not dossiers:
        raise SystemExit(f"aucun jeu dans {racine} (filtre '{filtre}')")
    return dossiers


def candidats_u(dossier, demandes):
    info = DatasetInfo(dossier).info
    presents = info.get("aux_candidates", ["env"])
    return [u for u in presents if not demandes or u in demandes]


def liste_taches(args):
    taches = []
    for dossier in jeux(args.racine, args.filtre):
        taches.append(("references", dossier.name, None, None, None))
        for graine in args.graines:
            taches.append(("vae", dossier.name, None, "vae", graine))
        for u in candidats_u(dossier, args.u):
            for variante in args.variantes:
                for graine in args.graines:
                    taches.append(("ivae", dossier.name, u, variante, graine))
    return taches


# ---------- execution ----------

def tags_du_jeu(ds, nom):
    return {"jeu": nom, "dag": "sans" if "_nodag" in nom else "avec",
            **{k: ds.info[k] for k in CLES_TAGS if k in ds.info}}


def residus(observees, latents):
    """X moins sa regression lineaire (avec constante) sur les latents."""
    X = observees.to_numpy(dtype=float)
    Z = np.column_stack([np.ones(len(X)), np.asarray(latents, dtype=float)])
    coef = np.linalg.lstsq(Z, X, rcond=None)[0]
    return pd.DataFrame(X - Z @ coef, columns=observees.columns)


def residus_nl(observees, latents, graine=0):
    """X moins sa prediction non lineaire (ridge a noyau gaussien) a partir des latents.
    Hyperparametres choisis par validation croisee ; residus hors echantillon (5 plis)
    pour ne pas absorber le bruit de X dans l'ajustement."""
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
    X = standardize(observees)
    Z = np.asarray(latents, dtype=float)
    Z = (Z - Z.mean(axis=0)) / (Z.std(axis=0) + 1e-12)
    k = Z.shape[1]
    grille = {"alpha": [1e-2, 1e-1, 1.0], "gamma": [0.1 / k, 0.5 / k, 2.0 / k]}
    plis = KFold(5, shuffle=True, random_state=graine)
    recherche = GridSearchCV(KernelRidge(kernel="rbf"), grille, cv=KFold(3, shuffle=True, random_state=graine))
    recherche.fit(Z, X)
    prediction = cross_val_predict(KernelRidge(kernel="rbf", **recherche.best_params_), Z, X, cv=plis)
    return pd.DataFrame(X - prediction, columns=observees.columns)


def confusion_non_lineaire(ds, args):
    """Faut-il calculer les variantes non lineaires (residus_nl) pour ce jeu ?"""
    return args.toujours_nl or ds.info.get("confounding", "linear") == "nonlinear"


def part_expliquee(observees, residus_df):
    """Part de variance de X (standardise) expliquee hors echantillon : 1 - var(residus)."""
    return float(1.0 - residus_df.to_numpy().var(axis=0).mean())


def u_en_colonnes(donnees, u):
    return pd.get_dummies(donnees[u].astype(str), prefix=u, dtype=float)


def faire_references(ds, donnees, tags, args):
    from causallearn.search.ScoreBased.GES import ges
    from evaluate_corpus import causallearn_to_adjacency
    lignes = []
    observees = list(ds.truth.columns)

    def ajouter(methode, adj, **extra):
        lignes.append({**tags, "methode": methode, **extra,
                       **score(adj.loc[observees, observees], ds.truth, ds.pairs)})

    ajouter("pc_seul", pc_seul(ds.observed, args.alpha))
    if args.avec_ges:
        G = ges(standardize(ds.observed), score_func="local_score_BIC")["G"].graph
        ajouter("ges_seul", causallearn_to_adjacency(G, observees))
    ajouter("fci", fci_graphe(ds.observed, args.alpha))
    graphes, infos = lrps_graphes(ds.observed, args.alpha)
    for methode, adj in graphes.items():
        ajouter(methode, adj, **infos)
    ajouter("oracle", pc_avec_tiers(ds.observed, ds.hidden.add_prefix("vrai_"), args.alpha), mcc_conf=1.0)
    ajouter("oracle_residus", pc_seul(residus(ds.observed, ds.hidden), args.alpha), mcc_conf=1.0)
    if confusion_non_lineaire(ds, args):
        r = residus_nl(ds.observed, ds.hidden)
        ajouter("oracle_residus_nl", pc_seul(r, args.alpha), mcc_conf=1.0,
                r2_latents=part_expliquee(ds.observed, r))
    for u in candidats_u(ds.folder, args.u):
        U = u_en_colonnes(donnees, u).iloc[:, 1:]  # une modalite de reference en moins
        ajouter("pc_avec_u", pc_avec_tiers(ds.observed, U, args.alpha), u=u)
        ajouter("fci_avec_u", fci_graphe(ds.observed, args.alpha, avant=U), u=u)
    return lignes


def faire_ivae(ds, donnees, tags, u, variante, graine, args):
    import torch
    from ivae_ameliore import ConfigIVAE, encoder, entrainer
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    observees = list(ds.truth.columns)
    X = standardize(ds.observed)
    reglages = dict(VARIANTES[variante])
    avec_u = reglages.pop("avec_u", True)
    U = u_en_colonnes(donnees, u).to_numpy() if avec_u else np.zeros((len(X), 0))
    cfg = ConfigIVAE(graine=graine, **reglages)
    modele, elbo_val = entrainer(X, U, cfg)
    Z = encoder(modele, X, U)
    k_pc = cfg.k_conf if cfg.k_conf > 0 else Z.shape[1]
    latents = pd.DataFrame(Z[:, :k_pc], columns=[f"z{i + 1}" for i in range(k_pc)])
    H = ds.hidden.to_numpy()
    commun = {**tags, "u": u if avec_u else "aucun", "variante": variante, "graine": graine,
              "elbo_val": elbo_val, "mcc_conf": mean_corr_coef(H, Z[:, :k_pc]),
              "mcc_tous": mean_corr_coef(H, Z)}
    adj_complet = pc_avec_tiers(ds.observed, latents, args.alpha)
    adj_pc = pc_seul(ds.observed, args.alpha)
    hybride = graphe_hybride(adj_pc, adj_complet, list(latents.columns), observees)
    lignes = [
        {**commun, "methode": "augmente", **score(adj_complet.loc[observees, observees], ds.truth, ds.pairs)},
        {**commun, "methode": "hybride", **score(hybride, ds.truth, ds.pairs)},
        {**commun, "methode": "residus",
         **score(pc_seul(residus(ds.observed, latents), args.alpha), ds.truth, ds.pairs)},
    ]
    if avec_u:
        # PC sur [u, z, X] : u comme variable de contexte (style CD-NOD), recommande par la
        # revue de Chris (les latents sont dependants entre eux a travers u)
        U_ctx = u_en_colonnes(donnees, u).iloc[:, 1:].reset_index(drop=True)
        avant = pd.concat([U_ctx, latents], axis=1)
        adj_u = pc_avec_tiers(ds.observed, avant, args.alpha)
        lignes.append({**commun, "methode": "augmente_u",
                       **score(adj_u.loc[observees, observees], ds.truth, ds.pairs)})
    if confusion_non_lineaire(ds, args):
        r = residus_nl(ds.observed, latents, graine)
        lignes.append({**commun, "methode": "residus_nl", "r2_latents": part_expliquee(ds.observed, r),
                       **score(pc_seul(r, args.alpha), ds.truth, ds.pairs)})
    return lignes


def executer(tache, args, cache):
    genre, nom, u, variante, graine = tache
    if nom not in cache:
        dossier = Path(args.racine) / nom
        ds = DatasetInfo(dossier)
        donnees = pd.read_csv(dossier / "data.csv")
        cache.clear()
        cache[nom] = (ds, donnees, tags_du_jeu(ds, nom))
    ds, donnees, tags = cache[nom]
    debut = time.time()
    try:
        if genre == "references":
            lignes = faire_references(ds, donnees, tags, args)
        else:
            lignes = faire_ivae(ds, donnees, tags, u, variante, graine, args)
        erreur = ""
    except Exception:  # une tache qui echoue ne doit pas bloquer le paquet
        erreur = traceback.format_exc(limit=3).replace("\n", " | ")
        lignes = [{**tags, "methode": genre, "u": u, "variante": variante, "graine": graine}]
    for ligne in lignes:
        ligne.update({"tache": genre, "secondes": round(time.time() - debut, 1), "erreur": erreur})
    return lignes


def faire_paquet(i, taches, args):
    """Execute un paquet. Les resultats sont ecrits apres chaque tache dans un fichier
    partiel : si SLURM coupe le job (limite de temps), une relance reprend la ou il s'est
    arrete. Le fichier final n'est cree que quand toutes les taches sont faites."""
    dossier = Path(args.sortie) / "parts"
    dossier.mkdir(parents=True, exist_ok=True)
    sortie = dossier / f"paquet_{i:05d}.csv"
    partiel = dossier / f"paquet_{i:05d}.partiel.csv"
    if sortie.exists() and not args.ecraser:
        print(f"paquet {i} deja fait : {sortie}")
        return
    debut_paquet = i * args.taille_paquet
    morceau = taches[debut_paquet:debut_paquet + args.taille_paquet]
    if not morceau:
        raise SystemExit(f"paquet {i} vide ({len(taches)} taches)")
    lignes, faites = [], set()
    if partiel.exists() and not args.ecraser:
        anciennes = pd.read_csv(partiel)
        lignes = anciennes.to_dict("records")
        faites = set(anciennes["indice_tache"].astype(int))
        print(f"paquet {i} : reprise, {len(faites)} taches deja faites", flush=True)
    cache = {}
    for k, tache in enumerate(morceau):
        indice = debut_paquet + k
        if indice in faites:
            continue
        nouvelles = executer(tache, args, cache)
        for ligne in nouvelles:
            ligne["indice_tache"] = indice
        lignes += nouvelles
        pd.DataFrame(lignes).to_csv(partiel, index=False)
        statut = "ERREUR" if nouvelles[0]["erreur"] else "ok"
        print(f"[{i}] {tache[0]} | {tache[1]} | u={tache[2]} | {tache[3]} | graine {tache[4]} | "
              f"{nouvelles[0]['secondes']} s | {statut}", flush=True)
    partiel.replace(sortie)


# ---------- fusion ----------

def fusion(args):
    parts = sorted(p for p in (Path(args.sortie) / "parts").glob("paquet_*.csv") if ".partiel" not in p.name)
    restants = sorted((Path(args.sortie) / "parts").glob("paquet_*.partiel.csv"))
    if restants:
        print(f"attention : {len(restants)} paquets inacheves (fichiers .partiel.csv), non fusionnes")
    if not parts:
        raise SystemExit("aucun paquet a fusionner")
    res = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    res.to_csv(Path(args.sortie) / "resultats.csv", index=False)
    res["erreur"] = res["erreur"].astype("string").fillna("")
    erreurs = res[res["erreur"] != ""]
    print(f"{len(parts)} paquets, {len(res)} lignes, {len(erreurs)} erreurs")
    if len(erreurs):
        print(erreurs[["jeu", "methode", "u", "variante", "graine", "erreur"]].head(10).to_string())
    res = res[res["erreur"] == ""].copy()

    # gain par rapport a PC seul, sur le meme jeu
    base = res[res["methode"] == "pc_seul"].set_index("jeu")
    for m in ["skel_f1", "spurious_rate"]:
        res[f"delta_{m}"] = res[m] - res["jeu"].map(base[m])
    res["methode_complete"] = res["methode"] + res["variante"].fillna("").map(lambda v: f"[{v}]" if v else "")
    res["u"] = res["u"].fillna("-")
    res.to_csv(Path(args.sortie) / "resultats_avec_gains.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 400)
    pd.set_option("display.max_columns", 30)
    groupes = [c for c in ["confounding", "fanout", "mechanism"] if c in res and res[c].nunique() > 1]
    groupes = groupes or ["fanout"]
    vue = res[res["u"].isin(["-", "env", "aucun"])]
    print("\n=== F1 du squelette (u = env pour les methodes qui en utilisent un) ===")
    print(vue.pivot_table(index="methode_complete", columns=groupes, values="skel_f1").round(2))
    print("\n=== taux de liens parasites, paires cumulees sur tous les jeux (plus bas = mieux) ===")
    sommes = vue.pivot_table(index="methode_complete", columns=groupes,
                             values=["spurious_found", "n_confounded_pairs"], aggfunc="sum")
    print((sommes["spurious_found"] / sommes["n_confounded_pairs"]).round(2))
    print("nombre de paires confondues par colonne :",
          sommes["n_confounded_pairs"].max().astype(int).to_dict())
    print("\n=== effet du choix de u (iVAE augmente, regime meanvar) : gain de F1 sur PC seul ===")
    ivae = res[(res["tache"] == "ivae") & (res["methode"] == "augmente")]
    if "regime" in ivae:
        ivae = ivae[ivae["regime"] == "meanvar"]
    print(ivae.pivot_table(index=["variante", "u"], columns=groupes,
                           values=["delta_skel_f1", "mcc_conf"]).round(2))


# ---------- main ----------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--racine", default="data/etape1")
    parser.add_argument("--sortie", default="results/etape1")
    parser.add_argument("--filtre", default="", help="expression reguliere sur le nom des jeux")
    parser.add_argument("--variantes", nargs="+", default=["ivae", "ivae_libres"])
    parser.add_argument("--u", nargs="*", default=[], help="candidats u a tester (defaut : tous)")
    parser.add_argument("--graines", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--taille-paquet", type=int, default=10)
    parser.add_argument("--paquet", type=int, default=None)
    parser.add_argument("--lister", action="store_true")
    parser.add_argument("--local", action="store_true", help="tous les paquets, a la suite")
    parser.add_argument("--fusion", action="store_true")
    parser.add_argument("--ecraser", action="store_true")
    parser.add_argument("--avec-ges", action="store_true", help="ajoute GES seul aux references (lent)")
    parser.add_argument("--toujours-nl", action="store_true",
                        help="calcule residus_nl et oracle_residus_nl meme si la confusion est lineaire")
    args = parser.parse_args()

    if args.fusion:
        fusion(args)
        return
    taches = liste_taches(args)
    n_paquets = -(-len(taches) // args.taille_paquet)
    if args.lister:
        print(f"{len(taches)} taches, {n_paquets} paquets (indices 0 a {n_paquets - 1})")
        return
    if args.local:
        for i in range(n_paquets):
            faire_paquet(i, taches, args)
        return
    i = args.paquet if args.paquet is not None else os.environ.get("SLURM_ARRAY_TASK_ID")
    if i is None:
        raise SystemExit("indiquer --paquet, --local, --lister ou --fusion")
    faire_paquet(int(i), taches, args)


if __name__ == "__main__":
    main()
