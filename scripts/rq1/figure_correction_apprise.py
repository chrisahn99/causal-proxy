"""Figure : correction de covariance avec un proxy appris, selon la densité du graphe entre X."""
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

entree = sys.argv[1] if len(sys.argv) > 1 else "correction_apprise.csv"
sortie = sys.argv[2] if len(sys.argv) > 2 else "correction_apprise.png"
d = pd.read_csv(entree)
d = d[d.n == 5000]
series = [("ivae_lin", "iVAE linéaire", "#C8641E", "-o"),
          ("ivae_lin_corrige", "iVAE linéaire + correction", "#2F6FDE", "-o"),
          ("xproj_corrige", "vraie moyenne a posteriori + correction", "#2F6FDE", "--s"),
          ("aucun", "sans proxy", "#9AA0A6", ":^")]
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#bdbdbd"})
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, k in zip(axes[:2], [5, 15]):
    s = d[d.k == k]
    for prox, lab, col, st in series:
        m = s[s.proxy == prox].groupby("degre").conf_relies.mean()
        ax.plot(m.index, m.values, st, color=col, lw=2, ms=7, label=lab)
    ax.set_title(f"{k} enfants par cause : paires confondues reliées", loc="left", fontsize=11)
    ax.set_xlabel("degré moyen du graphe entre X (0 = aucun lien X-X)")
    ax.set_xticks([0, 1, 2])
    ax.set_ylim(-0.03, 1.03)
    ax.grid(axis="y", color="#e7e7e7")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(fontsize=9, frameon=False, loc="center right")
ax = axes[2]
for prox, lab, col, st in series[:3] + [("vrai_H", "vrai H", "#14213D", ":D")]:
    m = d[d.proxy == prox].groupby("degre").faux_autres.mean()
    ax.plot(m.index, m.values, st, color=col, lw=2, ms=7, label=lab)
ax.set_title("faux liens entre paires non confondues (par graphe)", loc="left", fontsize=11)
ax.set_xlabel("degré moyen du graphe entre X")
ax.set_xticks([0, 1, 2])
ax.grid(axis="y", color="#e7e7e7")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=9, frameon=False, loc="upper left")
fig.text(0.01, 0.01, "Générateur de l'équipe, N = 5 000, 30 variables, 3 causes cachées, u = 10 environnements "
         "(rôle A), 6 graines. 3e panneau : moyenne sur 5 et 15 enfants ; vrai H et vraie moyenne corrigée se superposent.",
         fontsize=9, color="#555")
plt.tight_layout(rect=(0, 0.04, 1, 1))
plt.savefig(sortie, dpi=180)
