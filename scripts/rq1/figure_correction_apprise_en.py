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
series = [("ivae_lin", "linear iVAE", "#C8641E", "-o"),
          ("ivae_lin_corrige", "linear iVAE + correction", "#2F6FDE", "-o"),
          ("xproj_corrige", "true posterior mean + correction", "#2F6FDE", "--s"),
          ("aucun", "no proxy", "#9AA0A6", ":^")]
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#bdbdbd"})
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, k in zip(axes[:2], [5, 15]):
    s = d[d.k == k]
    for prox, lab, col, st in series:
        m = s[s.proxy == prox].groupby("degre").conf_relies.mean()
        ax.plot(m.index, m.values, st, color=col, lw=2, ms=7, label=lab)
    ax.set_title(f"{k} children per cause: confounded pairs linked", loc="left", fontsize=11)
    ax.set_xlabel("mean degree of the X graph (0 = no X-X edge)")
    ax.set_xticks([0, 1, 2])
    ax.set_ylim(-0.03, 1.03)
    ax.grid(axis="y", color="#e7e7e7")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(fontsize=9, frameon=False, loc="center right")
ax = axes[2]
for prox, lab, col, st in series[:3] + [("vrai_H", "true H", "#14213D", ":D")]:
    m = d[d.proxy == prox].groupby("degre").faux_autres.mean()
    ax.plot(m.index, m.values, st, color=col, lw=2, ms=7, label=lab)
ax.set_title("false links, unconfounded pairs (per graph)", loc="left", fontsize=11)
ax.set_xlabel("mean degree of the X graph")
ax.set_xticks([0, 1, 2])
ax.grid(axis="y", color="#e7e7e7")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=9, frameon=False, loc="upper left")
fig.text(0.01, 0.01, "Team generator, N = 5,000, 30 variables, 3 hidden causes, u = 10 environments "
         "(role A), 6 seeds. Panel 3: mean over 5 and 15 children; true H and corrected true posterior mean overlap.",
         fontsize=9, color="#555")
plt.tight_layout(rect=(0, 0.04, 1, 1))
plt.savefig(sortie, dpi=180)
