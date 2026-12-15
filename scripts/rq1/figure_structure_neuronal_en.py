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
series = [("ivae_neuronal", "neural iVAE", "#C8641E", "-o"),
          ("ivae_neuronal_corrige", "neural iVAE + correction", "#C8641E", "--o"),
          ("neuronal_structure", "neural iVAE, structured noise", "#2F6FDE", "-s"),
          ("neuronal_structure_corrige", "neural iVAE, structured noise + correction", "#2F6FDE", "--s"),
          ("vrai_H", "true H", "#14213D", ":D")]
panneaux = [("conf_relies", "confounded pairs linked"), ("faux_autres", "false links (unconfounded pairs)"),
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
    ax.set_xlabel("mean degree of the X graph")
    ax.set_xticks([0, 1, 2])
    ax.grid(axis="y", color="#e7e7e7")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylim(-0.03, 1.03)
poignees, etiquettes = axes[0].get_legend_handles_labels()
fig.legend(poignees, etiquettes, loc="lower center", ncol=5, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.05))
fig.text(0.01, 0.005, "Team generator, N = 5,000, 5 children per cause, 3 hidden causes, "
         "u = 10 environments (role A), 10 seeds, team neural iVAE (Ruche).", fontsize=9, color="#555")
plt.tight_layout(rect=(0, 0.12, 1, 1))
plt.savefig(sortie, dpi=180)
