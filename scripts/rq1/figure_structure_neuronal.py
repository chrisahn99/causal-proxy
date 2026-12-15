"""Figure : iVAE neuronal de l'équipe, avec et sans bruit structuré (résultats Ruche)."""
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

entree = sys.argv[1] if len(sys.argv) > 1 else "bruit_structure_neuronal.csv"
sortie = sys.argv[2] if len(sys.argv) > 2 else "bruit_structure_neuronal.png"
d = pd.read_csv(entree)
d = d[(d.n == 5000) & (d.k == 5)]
series = [("ivae_neuronal", "iVAE neuronal", "#C8641E", "-o"),
          ("ivae_neuronal_corrige", "iVAE neuronal + correction", "#C8641E", "--o"),
          ("neuronal_structure", "iVAE neuronal, bruit structuré", "#2F6FDE", "-s"),
          ("neuronal_structure_corrige", "iVAE neuronal, bruit structuré + correction", "#2F6FDE", "--s"),
          ("vrai_H", "vrai H", "#14213D", ":D")]
panneaux = [("conf_relies", "paires confondues reliées"), ("faux_autres", "faux liens (paires non confondues)"),
            ("r2_h", "R²(H | ẑ)")]
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#bdbdbd"})
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, (col, titre) in zip(axes, panneaux):
    for prox, lab, c, st in series:
        if col == "r2_h" and prox.endswith("corrige"):
            continue
        m = d[d.proxy == prox].groupby("degre")[col].mean()
        ax.plot(m.index, m.values, st, color=c, lw=2, ms=7, label=lab)
    ax.set_title(titre, loc="left", fontsize=11)
    ax.set_xlabel("degré moyen du graphe entre X")
    ax.set_xticks([0, 1, 2])
    ax.grid(axis="y", color="#e7e7e7")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylim(-0.03, 1.03)
poignees, etiquettes = axes[0].get_legend_handles_labels()
fig.legend(poignees, etiquettes, loc="lower center", ncol=5, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.05))
fig.text(0.01, 0.005, "Générateur de l'équipe, N = 5 000, 5 enfants par cause, 3 causes cachées, "
         "u = 10 environnements (rôle A), 10 graines, iVAE neuronal de l'équipe (Ruche).", fontsize=9, color="#555")
plt.tight_layout(rect=(0, 0.12, 1, 1))
plt.savefig(sortie, dpi=180)
