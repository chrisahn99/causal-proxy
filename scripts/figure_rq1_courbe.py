"""Figure RQ1 : part des paires confondues reliees a tort en fonction de N, par niveau de
pervasivite (nombre d'enfants par confondeur). Lit results/proxy/rq1_courbe/runs.csv et, si on
le donne en troisieme argument, la prediction de scripts/rq1_prediction.py (pointilles fins).

Usage : python scripts/figure_rq1_courbe.py [runs.csv] [sortie.png] [prediction.csv]"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

entree = sys.argv[1] if len(sys.argv) > 1 else "results/proxy/rq1_courbe/runs.csv"
sortie = sys.argv[2] if len(sys.argv) > 2 else "results/proxy/rq1_courbe/rq1_courbe.png"
prediction = pd.read_csv(sys.argv[3]) if len(sys.argv) > 3 else None
if prediction is not None:
    prediction = prediction[prediction.alpha == 0.01]
d = pd.read_csv(entree)
d = d[(d.learner == "pc_always") & (d.alpha == 0.01)]
couleurs = {0.8: "#84b9f3", 0.9: "#338ced", 0.95: "#1b64be", 0.98: "#0e3d7e"}
N = sorted(d.n_samples.unique())
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
                     "xtick.color": "#555", "ytick.color": "#555"})
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
def etiqueter(ax, etiquettes, x, ecart=0.055):
    """Place les etiquettes a droite des courbes en evitant qu'elles se chevauchent."""
    etiquettes = sorted(etiquettes, key=lambda e: e[0])
    places = []
    for y, texte, couleur in etiquettes:
        if places and y - places[-1] < ecart:
            y = places[-1] + ecart
        places.append(y)
        ax.text(x, y, texte, va="center", fontsize=9, color=couleur)


for ax, c in zip(axes, [2, 5, 15]):
    sous = d[d.hidden_children == c]
    etiquettes = []
    for r2, col in couleurs.items():
        m = sous[sous.r2_target == r2].groupby("n_samples").frac_confounded_pairs_linked.mean()
        ax.plot(m.index, m.values, "-o", color=col, lw=2, ms=7, mec="white", mew=1.5)
        if prediction is not None:
            p = prediction[(prediction.hidden_children == c) & (prediction.r2_target == r2)].sort_values("n_samples")
            ax.plot(p.n_samples, p.pred_min, linestyle=(0, (2, 2)), color=col, lw=1.3)
        etiquettes.append((m.values[-1], f"R² = {r2}", "#222"))
    for nom, style, lab in [("none", "--", "sans proxy"), ("oracle|k=q-1", "-.", "1 confondeur manquant")]:
        m = sous[sous.proxy == nom].groupby("n_samples").frac_confounded_pairs_linked.mean()
        ax.plot(m.index, m.values, style, color="#6b6b6b", lw=2)
        etiquettes.append((m.values[-1], lab, "#555"))
    etiqueter(ax, etiquettes, N[-1] * 1.1)
    n_paires = sous.n_confounded_pairs.mean()
    ax.set_title(f"{c} enfants par confondeur ({n_paires:.0f} paires confondues)", loc="left", fontsize=11)
    ax.set_xscale("log")
    ax.set_xticks(N)
    ax.set_xticklabels([f"{n // 1000} k" for n in N])
    ax.minorticks_off()
    ax.set_xlim(N[0] * 0.8, N[-1] * 4)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("taille de l'échantillon N")
    ax.grid(axis="y", color="#e7e7e7", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("part des paires confondues reliées à tort")
legende = ("PC (Fisher, α = 0,01) en conditionnant sur un proxy bruité de qualité R²(H | ẑ) fixée. "
           "30 variables, 3 confondeurs, 10 graines de données.")
if prediction is not None:
    legende += " Pointillés fins : prédiction théorique (même couleur)."
fig.text(0.01, 0.01, legende, fontsize=9, color="#555")
plt.tight_layout(rect=(0, 0.04, 1, 1))
plt.savefig(sortie, dpi=200)
