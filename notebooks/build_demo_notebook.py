"""Builds ``01_toy_pipeline_demo.ipynb`` from the cells below.

Edit the cells here (easier to diff/review than JSON), then run::

    python notebooks/build_demo_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/01_toy_pipeline_demo.ipynb
"""

from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md(r"""
# iVAE → causal discovery on a toy gut microbiome

**CEI 2026 · causality under hidden confounding.** This notebook runs the whole pipeline from the kick-off meeting (slide 34) on a synthetic dataset where **we know the truth**:

| Data | 1 · iVAE | 2 · Causal graph | 3 · Decoding |
|---|---|---|---|
| microbe abundances **x** + auxiliary variables **u** (age, diet, sex) | identifiable latent space **ẑ** that isolates the hidden confounders **H** | PC on the microbes, using ẑ in place of the unmeasured H | map latents and edges back onto the microbes |

Running it top to bottom takes about a minute on a laptop CPU.

> **Kernel:** select the `Python (cei-ivae)` kernel (see `docs/INSTALL.md`). If `import cei_ivae` fails, the package is not installed in the active kernel.
""")

code(r"""
%matplotlib inline
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt

import cei_ivae
from cei_ivae.data import make_toy_microbiome, DataConfig, prepare_data, describe_auxiliary
from cei_ivae.models import IVAEConfig
from cei_ivae.training import TrainConfig, train_ivae, encode_latents
from cei_ivae.metrics import mean_corr_coef, graph_metrics
from cei_ivae.causal import CausalConfig, discover, latent_loadings, latent_footprints
from cei_ivae import plotting as P

print("cei_ivae", cei_ivae.__version__)
""")

md(r"""
## 0 · The toy world

`make_toy_microbiome` simulates a structural causal model:

* 10 taxa with a few **true** causal links (taxon *i* → taxon *j*),
* 3 **hidden factors H** (think immune state, transit time, past antibiotics) that each act on 5 taxa and are **never observed**,
* recorded metadata: `age`, `age_group`, `diet`, `sex`. The **(age group × diet)** segment changes the variance (and mean) of H, which is exactly the iVAE assumption. `sex` is **uninformative** on purpose.
""")

code(r"""
toy = make_toy_microbiome(n_samples=5000, n_microbes=10, n_hidden=3, hidden_children=5, seed=1)
display(toy.df.head())

names = toy.feature_cols
print("True microbe -> microbe edges:", [(names[i], names[j]) for i, j in zip(*np.nonzero(toy.adj_microbes))])
for k, row in enumerate(toy.adj_hidden):
    print(f"H{k+1} acts on", [names[j] for j in np.flatnonzero(row)])
print(f"\n{len(toy.spurious_pairs())} pairs of taxa are correlated ONLY because of a hidden factor.")
""")

code(r"""
# The true graph, hidden factors included (orange = hidden)
full_names = toy.hidden_names + names
k = len(toy.hidden_names)
A_true = np.zeros((len(full_names),) * 2, dtype=int)
A_true[:k, k:] = toy.adj_hidden
A_true[k:, k:] = toy.adj_microbes
fig, ax = plt.subplots(figsize=(5.5, 5.5))
POS = P.plot_graph(A_true, full_names, latent_names=toy.hidden_names, ax=ax, title="Ground truth (H hidden)")
""")

md(r"""
## 1 · Prepare the data

What the pipeline sees is **only the table** `toy.df`. A `DataConfig` says which columns are taxa (**x**), which are auxiliary variables (**u**), and how to pre-process. Real data uses exactly the same object; see `configs/template_real_data.yaml`.
""")

code(r"""
data_cfg = DataConfig(
    feature_prefix="taxon_",                       # x = every column starting with taxon_
    aux=[{"column": "age_group", "type": "categorical"},
         {"column": "diet", "type": "categorical"}],
    aux_combine=True,                              # u = one-hot of the age_group x diet segment (10 segments)
    preprocessing=[{"name": "standardize"}],       # real counts: filter_prevalence -> clr -> standardize
)
data = prepare_data(data_cfg, df=toy.df)
print(data.summary())
describe_auxiliary(toy.df, data_cfg.aux)
""")

md(r"""
## 2 · Step 1: train the iVAE

The model (`cei_ivae.models.IVAE`) follows Khemakhem et al. (2020):

$$ p(z\mid u)=\prod_i \mathcal N\!\big(z_i;\,0,\lambda_i(u)\big),\qquad p(x\mid z)=\mathcal N\!\big(x;\,f(z),\sigma^2\big),\qquad q(z\mid x,u)=\mathcal N\!\big(g(x,u),\,v(x,u)\big) $$

It is trained by maximising the ELBO. Because the prior variances change with **u**, the latents are identifiable up to permutation and rescaling. Because this is synthetic data, we can track the **MCC** between ẑ and the true H (1 = perfect).
""")

code(r"""
model_cfg = IVAEConfig(latent_dim=3, hidden_dim=64, n_layers=3, activation="xtanh",
                       prior_mean="zero", decoder_var="learn")
train_cfg = TrainConfig(epochs=400, lr=3e-3, batch_size=128, early_stopping_patience=30, log_every=50, seed=0)

result = train_ivae(data.X, data.U, model_cfg, train_cfg, Z_true=toy.hidden)
Z = encode_latents(result.model, data.X, data.U)          # (n_samples, 3): the latent representation
print(f"\nMCC(true H, z_hat) = {mean_corr_coef(toy.hidden, Z):.3f}   (training took {result.runtime_s:.0f}s)")
P.plot_training_history(result.history);
""")

code(r"""
P.plot_latents_vs_truth(toy.hidden, Z);
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
P.plot_latents_by_aux(Z, toy.df["diet"], ax=axes[0], title="latent space coloured by diet")
P.plot_latents_by_aux(Z, toy.df["sex"], ax=axes[1], title="... and by sex (uninformative)");
""")

md(r"""
### Testing hypotheses on the auxiliary variable

Identifiability **depends on the choice of u**. Below we retrain with three hypotheses:

* the right one (age group × diet),
* an uninformative one (sex),
* none (a plain VAE, which is not identifiable).

On real data there is no MCC. The **held-out ELBO** (lower −ELBO is better) is the criterion we can still compute. `scripts/sweep_aux.py` runs this kind of comparison from the command line.
""")

code(r"""
hypotheses = {
    "age_group x diet": dict(aux=["age_group", "diet"], aux_combine=True),
    "sex":              dict(aux=["sex"]),
    "none (plain VAE)": dict(aux=[]),
}
rows = []
for label, kw in hypotheses.items():
    d = prepare_data(DataConfig(feature_prefix="taxon_", **kw), df=toy.df)
    r = train_ivae(d.X, d.U, model_cfg, TrainConfig(epochs=400, lr=3e-3, early_stopping_patience=30, log_every=0))
    rows.append(dict(u=label, aux_dim=d.U.shape[1], MCC=mean_corr_coef(toy.hidden, encode_latents(r.model, d.X, d.U)),
                     heldout_neg_ELBO=r.best_val_loss))
pd.DataFrame(rows).round(3)
""")

md(r"""
## 3 · Step 2: causal discovery with PC

We compare three ways to run PC (`causal-learn`, Fisher-z test, α = 0.01) and score the **microbe–microbe** graph against the truth:

1. **observed**: PC on the taxa only. Hidden confounders produce spurious links.
2. **augmented** (our pipeline): PC on `[x, ẑ]`. Tiered background knowledge forbids microbe → latent edges, so ẑ plays the role of the unmeasured H.
3. **oracle**: PC on `[x, H]` with the *true* hidden factors. This is the upper bound a perfect representation would reach.

Edge colours: **green** = true edge, **red** = spurious, dotted grey = missed, orange = latent → microbe.
""")

code(r"""
ccfg = CausalConfig(alpha=0.01, indep_test="fisherz")
runs = {
    "observed (naive)":  discover(data.X, names, mode="observed", config=ccfg),
    "augmented [x, z_hat]": discover(data.X, names, Z, ["z1", "z2", "z3"], mode="augmented", config=ccfg),
    "oracle [x, H]":     discover(data.X, names, toy.hidden, toy.hidden_names, mode="augmented", config=ccfg),
}
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
table = []
for ax, (label, res) in zip(axes, runs.items()):
    g = res.graph
    lat = [n for n in g.names if n not in names]
    true = np.zeros((len(g.names),) * 2, dtype=int)
    idx = [g.names.index(f) for f in names]
    true[np.ix_(idx, idx)] = toy.adj_microbes
    P.plot_graph(g.adj, g.names, true_adj=true, latent_names=lat, ax=ax, title=label)
    m = graph_metrics(toy.adj_microbes, res.feature_graph.adj, names)
    table.append(dict(method=label, skeleton_F1=m["skeleton_f1"], precision=m["skeleton_precision"],
                      recall=m["skeleton_recall"], SHD=m["shd"], spurious=len(m["extra_edges"]),
                      missed=len(m["missing_edges"])))
P.graph_legend(axes[1]); plt.tight_layout(); plt.show()
pd.DataFrame(table).round(2)
""")

md(r"""
**How to read this.** Adding the iVAE latents removes a good share of the spurious, confounder-induced links. It does not yet reach the oracle, for two reasons:

* ẑ is only an *estimate* of H (MCC < 1). Residual confounding remains, and with thousands of samples the CI test picks it up.
* ẑ = g(x, u) is computed **from the microbes themselves**, so conditioning on it can also hide some true edges.

Closing this gap is one of the project's research questions. `scripts/benchmark_toy.py` measures it over many random seeds.
""")

md(r"""
## 4 · Step 3: decoding (latents → microbes)

The decoder f(z) tells us which taxa each latent drives. We use the mean absolute Jacobian |∂f/∂z|. This is the estimated **footprint** of each hidden confounder. Latent columns are in arbitrary order (identifiability holds up to permutation).
""")

code(r"""
L = latent_loadings(result.model, Z, names, ["z1", "z2", "z3"])
P.plot_loadings(L, toy.adj_hidden)
plt.show()
print("decoder footprints (loading >= 0.5):", latent_footprints(L, 0.5))
print("PC-augmented latent -> microbe edges:", runs["augmented [x, z_hat]"].latent_children)
""")

md(r"""
### Latent-only mode (and why it is nearly empty by design)

`mode="latent"` runs PC on ẑ alone and maps the edges back to microbes through the footprints above. The plain iVAE prior makes latents **independent given u**, so any edges found there come from u-dependent means, not from causal links between factors. Learning *causal* relations **between** latents needs a structured prior (CausalVAE, CPTiVAE, …), which is a possible extension.
""")

code(r"""
lat_res = discover(data.X, names, Z, ["z1", "z2", "z3"], mode="latent", config=ccfg, footprints=latent_footprints(L))
print(lat_res.graph)
""")

md(r"""
## 5 · Same thing in one call (config-driven)

Everything above is wrapped in `run_pipeline`. That is what `python scripts/run_pipeline.py --config configs/toy.yaml` executes. It also writes latents, graphs, metrics and figures to `outputs/<run_name>/`.
""")

code(r"""
from cei_ivae.pipeline import PipelineConfig, run_pipeline
toy.save("../data/toy")                                   # writes the CSV + ground truth used by the config
cfg = PipelineConfig.from_yaml("../configs/toy.yaml")
cfg.data.path = "../data/toy/toy_microbiome.csv"
cfg.data.ground_truth = "../data/toy/toy_microbiome_ground_truth.npz"
cfg.output_dir, cfg.run_name = "../outputs", "toy_from_notebook"
cfg.training.log_every = 0
res = run_pipeline(cfg)
""")

md(r"""
## 6 · Plugging in your own dataset

1. Put the table(s) in `data/raw/` (git-ignored: **never commit patient data**).
2. `cp configs/template_real_data.yaml configs/my_cohort.yaml`, then set the feature columns, the auxiliary variables and the pre-processing (`filter_prevalence → clr → standardize`).
3. `python scripts/run_pipeline.py --config configs/my_cohort.yaml`
4. Compare choices of u and latent dimension with `scripts/sweep_aux.py` (held-out ELBO).

See `docs/ADDING_A_DATASET.md`.

## Open questions to explore

* Close the gap between *augmented* and *oracle* (cross-fitting, encoders that don't see x_j when testing x_j, conditioning on the posterior distribution rather than its mean, …).
* Non-Gaussian / nonlinear CI tests (`indep_test="kci"`), and GES / LOAD in place of PC.
* Choosing the number of latents and validating u on real cohorts.
* Compositional effects of CLR on CI tests; count-based decoders (negative binomial / ZINB).
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python (cei-ivae)", "language": "python", "name": "cei-ivae"},
    "language_info": {"name": "python"},
}
out = Path(__file__).with_name("01_toy_pipeline_demo.ipynb")
nbf.write(nb, out)
print(f"wrote {out}")
