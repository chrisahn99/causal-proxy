# The pipeline: concepts, design choices, baseline results

## 1. The question

Gut-microbiome cohorts give us abundances of many taxa per person, plus some metadata (age, sex, diet, …). Some **hidden factors H** are never recorded: immune state, transit time, past antibiotics. Each one acts on several taxa at once, which creates **spurious** taxon–taxon associations. A causal discovery algorithm run on the taxa alone reports those associations as edges.

> **Research question:** can we recover the true causal relations between microbes when hidden factors create spurious correlations?

## 2. The three steps (kick-off slide 34)

```text
 Data                 1 · iVAE                   2 · Causal graph              3 · Decoding
 x = abundances  ──►  ẑ = E[z | x, u]       ──►  PC on [x, ẑ]             ──►  latent footprints,
 u = age/sex/diet     identifiable latents        (tiers: ẑ before x)          microbe–microbe graph
                      ≈ hidden factors H          → microbe subgraph
```

| Step | Code | Output |
|---|---|---|
| data | `cei_ivae.data` (`prepare_data`, `DataConfig`) | `X` (pre-processed taxa), `U` (encoded aux) |
| 1 · iVAE | `cei_ivae.models.IVAE`, `cei_ivae.training.train_ivae` | trained model, `latents.csv` |
| 2 · causal graph | `cei_ivae.causal.discover` (wraps `causal-learn` PC) | graphs, `graph_<mode>.csv` |
| 3 · decoding | `cei_ivae.causal.latent_loadings`, `latent_footprints` | `loadings.csv`, latent → microbe map |
| all | `cei_ivae.pipeline.run_pipeline` / `scripts/run_pipeline.py` | `outputs/<run>/` |

## 3. The iVAE in one paragraph

Khemakhem, Kingma, Monti & Hyvärinen, *VAEs and nonlinear ICA: a unifying framework*, AISTATS 2020 (`../1907.04809v4.pdf`).

A plain VAE is **not identifiable**: any rotation or mixing of the latents explains the data equally well, so "latent 1" has no stable meaning (slide 32). The iVAE makes the prior **conditionally factorial given an observed auxiliary variable u**:

$$p(z\mid u) = \prod_i \mathcal N\big(z_i;\ \mu_i(u),\ \lambda_i(u)\big), \qquad x = f(z) + \varepsilon .$$

**Theorem 1** says this: if the prior parameters vary *enough* across values of u, the latents are recovered up to permutation and component-wise transformations. "Enough" means at least `n·k + 1` distinct values of u that give linearly independent parameter changes. With a Gaussian prior and variance-only modulation (k = 1), that means **at least `latent_dim + 1` segments** of u. Training maximises the usual ELBO, with the encoder `q(z | x, u)`.

**Practical consequences for u:**

* u must actually *change* the distribution of the hidden factors. In the toy data, age group × diet does and sex doesn't. The notebook shows MCC 0.97 vs 0.84 vs 0.76 (plain VAE).
* On real data, the true H is unknown. Compare hypotheses with the **held-out ELBO** (`scripts/sweep_aux.py`). In the toy data it ranks the hypotheses the same way MCC does.

### Relation to the original code (`iVAE-master/`)

| Original | Here | Note |
|---|---|---|
| `models/nets.py::iVAE`, `cleanIVAE` | `models/ivae.py::IVAE` | same model, documented; analytic KL; learnable per-feature decoder variance; optional u-dependent prior mean; `aux_dim=0` gives a plain VAE |
| `metrics/mcc.py` | `metrics.py::mean_corr_coef` | same definition (Hungarian matching of \|corr\|) |
| `data/data.py` (segment-wise ICA sources, MLP mixing) | `data/toy.py` | replaced by a *causal* toy model: SCM over microbes + confounders |
| `runners/ivae.py`, `models/wrappers.py` | `training.py` | early stopping, validation ELBO, LR schedule |
| β-TC-VAE / FactorVAE terms (`a,b,c,d,gamma`), TCL, discrete & MNIST variants | *not ported* | not needed for tabular data; easy to add back if needed |

## 4. Causal-discovery modes

| `mode` | PC runs on | Purpose |
|---|---|---|
| `observed` | `X` | naive baseline: hidden confounders → spurious edges |
| `augmented` (default) | `[X, ẑ]`, with tiers `ẑ ≺ X` | ẑ stands in for the unmeasured H; the microbe subgraph is the answer |
| `latent` | `ẑ` only, then mapped to microbes through the decoder footprints | follows the slide's wording; **nearly empty by design** (see below) |
| *oracle* (evaluation only) | `[X, H_true]` | upper bound reachable with a perfect representation |

**Why `latent` is degenerate.** The iVAE prior makes the latents independent given u. Edges between latents can only come from u-dependent means (marginal dependence), not from causal links between hidden factors. Learning a causal graph *between* latents needs a structured prior (CausalVAE, CPTiVAE, … see refs [4–6] of the kick-off).

**Background knowledge.** `use_tiers: true` places the latents in an earlier tier than the microbes, so PC can never orient microbe → latent. This uses causal-learn's `BackgroundKnowledge.add_node_to_tier`.

**Graph convention.** Everywhere in the package: `A[i, j] = 1, A[j, i] = 0` means `i → j`, and `A[i, j] = A[j, i] = 1` means `i — j` (undirected).

## 5. Baseline results on the toy data

`python scripts/benchmark_toy.py --seeds 0 1 2 3 4`

Settings: 10 taxa, 3 hidden factors × 5 children, 5000 samples, linear-Gaussian SCM, Fisher-z, α = 0.01.

| method | MCC | skeleton precision | recall | F1 | SHD | spurious | missed |
|---|---|---|---|---|---|---|---|
| observed (PC on X) | – | 0.19 | 0.52 | 0.28 | 15.2 | 11.2 | 2.4 |
| **augmented (PC on [X, ẑ])** | 0.97 | 0.19 | 0.33 | 0.23 | **10.6** | **7.0** | 3.2 |
| oracle (PC on [X, H]) | – | 0.74 | 0.56 | 0.62 | 4.4 | 1.2 | 2.2 |

**Reading.** The iVAE recovers the confounders well (MCC ≈ 0.97). Using ẑ removes about 40 % of the spurious edges and lowers SHD by about 30 %, but the result is still far from the oracle, and slightly more true edges are lost. Two mechanisms explain the gap:

1. **Imperfect proxy.** ẑ ≈ H up to noise. With thousands of samples, the CI test detects the residual confounding that remains.
2. **ẑ is a function of X.** ẑ = g(x, u) uses every taxon, including the two being tested. Conditioning on it can "explain away" true dependencies (lost true edges), and in principle it can even create new ones.

These are the first research targets. Some directions:

* cross-fitting;
* leave-one-out encoders, so that ẑ used for testing x_j ⫫ x_k is not computed from x_j, x_k;
* testing with the posterior *distribution* rather than its mean;
* CI tests robust to proxy noise;
* GES / LOAD instead of PC.

## 6. Where to extend

| You want to … | Touch |
|---|---|
| add a pre-processing step | write `f(DataFrame) -> DataFrame`, register it in `data/preprocessing.py::PREPROCESSING_STEPS` |
| try another prior / decoder (Laplace, NB/ZINB counts, …) | `models/ivae.py` (`prior_params`, `decoder_params`, `loss`) |
| replace PC with GES / LOAD | write a function returning a `CausalGraph` next to `causal/pc.py`, call it in `causal/discovery.py` |
| add a discovery mode | `causal/discovery.py::discover` (+ `MODES`) |
| new synthetic scenario | `data/toy.py::make_toy_microbiome` (nonlinear mechanisms already supported via `mechanism="nonlinear"`) |
| new metric | `metrics.py` |
