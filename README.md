# 2026-iVAE: causality under hidden confounding in the gut microbiome

CEI 2026 project (CentraleSupélec × LISN, Lusis chair).

**Goal:** recover the true causal links between microbes when **unmeasured factors** (immune state, transit time, past antibiotics, …) create spurious correlations. The approach has three steps:

1. learn those hidden factors with an **identifiable VAE (iVAE)**, using recorded **auxiliary variables** (age, sex, diet);
2. feed the latents to a **causal discovery** algorithm (PC for now; GES or LOAD later);
3. map the result back onto the microbes.

```text
 Data                  1 · iVAE                  2 · Causal graph             3 · Decoding
 abundances x    ──►   latents ẑ that       ──►  PC on [x, ẑ]           ──►   relations mapped back
 + aux u (age,         isolate the hidden        → microbe graph,             onto the observed
   sex, diet)          confounders H             cleaned of spurious links    microbes
```

Reference: Khemakhem, Kingma, Monti, Hyvärinen. *Variational Autoencoders and Nonlinear ICA: A Unifying Framework.* AISTATS 2020 ([arXiv:1907.04809](https://arxiv.org/abs/1907.04809)).

---

## Quick start (5 minutes)

```bash
git clone https://gitlab-student.centralesupelec.fr/popineau/2026-ivae.git && cd 2026-ivae
git checkout scaffold

# environment (Python 3.11) -- or use conda, see docs/INSTALL.md
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[notebook,dev]"
python -m ipykernel install --user --name cei-ivae --display-name "Python (cei-ivae)"

# check + run on the toy data
pytest -q
python scripts/make_toy_data.py
python scripts/run_pipeline.py --config configs/toy.yaml

# demo notebook (kernel: "Python (cei-ivae)")
jupyter lab notebooks/01_toy_pipeline_demo.ipynb
```

**Full setup instructions** are in [docs/INSTALL.md](docs/INSTALL.md): venv and conda routes, Jupyter / VS Code kernels, GPU, cluster, troubleshooting.

---

## Current research direction: learned confounder proxies (start here)

**Question:** *when does conditioning on learned confounder proxies help structure learning?* The work is split into four research questions, one per team member:

| | research question | mechanism |
|---|---|---|
| RQ1 | does the spurious-edge rate rise with N at fixed R²(H\|ẑ)? | residual confounding |
| RQ2 | do leave-pair-out encoders reduce missed edges? | leakage |
| RQ3 | do iVAE, VAE and PCA proxies at matched R² give matched graphs? | invariance |
| RQ4 | do ground-truth-free diagnostics predict the gain over naive PC? | diagnostics |

```bash
pytest -q tests/test_proxy.py
python scripts/proxy_sweep.py --config configs/proxy/smoke.yaml --workers 4      # ~10 s
python scripts/proxy_summary.py --out results/proxy/smoke
python scripts/proxy_sweep.py --config configs/proxy/rq2_leave_pair_out.yaml --workers 8
```

* **Research direction, plan and pipeline guide (PDF):** [docs/research_direction/research_direction.pdf](docs/research_direction/research_direction.pdf)
* **Code reference:** [docs/PROXY_STUDY.md](docs/PROXY_STUDY.md)
* **Code:** `src/cei_ivae/proxy/`
  * generator, with u roles A to E
  * proxies, with in-sample, cross-fitted and leave-pair-out encoders
  * always-conditioning PC and CI tests
  * metrics and diagnostics
  * sweeps and analysis
* **Configs:** `configs/proxy/`

---

## Graph corpus for the failure-mode study (`pipeline/failure_modes`)

Feed one or many tabular datasets. The pipeline runs **iVAE → PC on [observed variables, latents]** under a grid of configurations, and stores every causal graph with its metadata. Each configuration is a set of reproducible strategies:
- how `u` is chosen;
- how the latent dimension is chosen;
- the iVAE hyper-parameter preset;
- the PC parameters.

A ledger tracks every run.

```bash
python scripts/make_synthetic_corpus.py --out data/synthetic_corpus
python scripts/run_graph_grid.py --data data/synthetic_corpus --grid configs/grids/quick.yaml --out results/graph_corpus
python scripts/ledger.py summary --out results/graph_corpus
```

* Usage guide: [docs/GRAPH_CORPUS.md](docs/GRAPH_CORPUS.md)
* PDF tutorial with the parameter grids: [docs/tutorial/graph_corpus_tutorial.pdf](docs/tutorial/graph_corpus_tutorial.pdf)
* Generic synthetic failure-mode study (generic SCMs, controlled masking): [docs/SYNTHETIC_STUDY.md](docs/SYNTHETIC_STUDY.md)
* Archived microbiome-inspired synthetic study (self-contained): [synthetic_microbiome/](synthetic_microbiome/README.md)

---

## Repository layout

```text
2026-ivae/
├── README.md                  ← you are here
├── pyproject.toml             package definition (pip install -e .)
├── requirements.txt           pip route
├── environment.yml            conda route
├── configs/
│   ├── toy.yaml               full pipeline on the toy dataset
│   ├── grids/                 configuration grids (quick, ofat, standard, full)
│   ├── datasets/              example dataset manifest
│   └── template_real_data.yaml   copy & edit for a real cohort
├── src/cei_ivae/              the Python package
│   ├── data/
│   │   ├── dataset.py         DataConfig, prepare_data: table -> (X, U)
│   │   ├── preprocessing.py   prevalence filter, CLR, standardize, ...
│   │   ├── auxiliary.py       encoding of the auxiliary variables u
│   │   └── toy.py             synthetic confounded microbiome with ground truth
│   ├── models/ivae.py         the iVAE (prior p(z|u), encoder q(z|x,u), decoder p(x|z))
│   ├── training.py            train_ivae, encode_latents, save/load_model
│   ├── causal/
│   │   ├── pc.py              PC wrapper (causal-learn) -> CausalGraph
│   │   ├── discovery.py       modes: observed | augmented | latent
│   │   └── decoding.py        decoder loadings, latent footprints
│   ├── failure_modes/         graph-corpus pipeline: datasets, strategies, grid, runner, store/ledger
│   ├── proxy/                 learned-confounder-proxy study (generator, encoders, CI tests, learners, sweeps)
│   ├── metrics.py             MCC (latent recovery), graph metrics (F1, SHD, ...)
│   ├── plotting.py            figures
│   └── pipeline.py            config-driven end-to-end runner
├── scripts/
│   ├── make_toy_data.py       generate data/toy/
│   ├── run_pipeline.py        data -> iVAE -> PC -> decoding (everything)
│   ├── train_ivae.py          step 1 only, exports latents.csv
│   ├── run_causal_discovery.py   step 2 only, from any latents.csv
│   ├── sweep_aux.py           compare choices of u / latent_dim (held-out ELBO, MCC)
│   ├── benchmark_toy.py       multi-seed benchmark: naive vs iVAE vs oracle
│   ├── make_synthetic_corpus.py  synthetic datasets in several regimes (with ground truth)
│   ├── run_graph_grid.py      datasets x grid -> causal-graph corpus + ledger
│   ├── ledger.py              summary / show / failed / rebuild
│   ├── proxy_sweep.py         run / resume a proxy-study sweep (configs/proxy/*.yaml)
│   └── proxy_summary.py       quick tables and predictive validity from a sweep
├── notebooks/
│   ├── 01_toy_pipeline_demo.ipynb   ← start here
│   └── build_demo_notebook.py       source of the notebook (edit this, then rebuild)
├── tests/                     pytest suite (~10 s)
├── docs/
│   ├── INSTALL.md             environment + kernel setup
│   ├── PIPELINE.md            concepts, design choices, baseline results, how to extend
│   ├── ADDING_A_DATASET.md    plug-and-play guide for a new cohort
│   ├── GRAPH_CORPUS.md        graph-corpus pipeline guide
│   └── tutorial/              PDF tutorial (+ LaTeX source and figure script)
├── data/                      (git-ignored except README; real data in data/raw/)
├── outputs/                   (git-ignored) one folder per run
└── results/                   (git-ignored) graph corpora
```

---

## Using it

### From the command line

```bash
# everything, driven by a YAML config
python scripts/run_pipeline.py --config configs/toy.yaml

# override any config entry on the fly
python scripts/run_pipeline.py --config configs/toy.yaml --run-name toy_sex \
    --set "data.aux=[sex]" data.aux_combine=false

# test hypotheses for the auxiliary variable u and the number of latents
python scripts/sweep_aux.py --config configs/toy.yaml --aux age_group,diet sex none --latent-dims 2 3 4

# benchmark the causal step over several random toy worlds
python scripts/benchmark_toy.py --seeds 0 1 2 3 4
```

Each run writes `outputs/<run_name>/`, containing:

* `latents.csv` (the representation);
* `graph_<mode>.csv` (edge lists);
* `loadings.csv` (latent → microbe);
* `metrics.json`, `model.pt`, `config.yaml`;
* `figures/`.

### From Python

```python
from cei_ivae.data import DataConfig, prepare_data
from cei_ivae.models import IVAEConfig
from cei_ivae.training import TrainConfig, train_ivae, encode_latents
from cei_ivae.causal import CausalConfig, discover

data = prepare_data(DataConfig(path="data/toy/toy_microbiome.csv", feature_prefix="taxon_",
                               aux=["age_group", "diet"], aux_combine=True))
res = train_ivae(data.X, data.U, IVAEConfig(latent_dim=3), TrainConfig(epochs=300, lr=3e-3))
Z = encode_latents(res.model, data.X, data.U)                       # step 1: latents

g = discover(data.X, data.feature_names, Z, mode="augmented",       # step 2: PC on [X, Z]
             config=CausalConfig(alpha=0.01))
print(g.feature_graph.edges())                                      # microbe -> microbe
print(g.latent_children)                                            # step 3: latent footprints
```

Every public function and class has a docstring: `help(cei_ivae.causal.discover)`.

### With your own data

Follow [docs/ADDING_A_DATASET.md](docs/ADDING_A_DATASET.md): copy `configs/template_real_data.yaml`, point it to your table, choose the taxa columns, the auxiliary variables and the pre-processing (`filter_prevalence → clr → standardize`), then run the pipeline.

---

## Where we stand (toy baseline)

| PC on … | skeleton F1 | SHD | spurious edges | missed edges |
|---|---|---|---|---|
| microbes only (naive) | 0.28 | 15.2 | 11.2 | 2.4 |
| microbes + iVAE latents | 0.23 | 10.6 | 7.0 | 3.2 |
| microbes + **true** H (oracle) | 0.62 | 4.4 | 1.2 | 2.2 |

These are averages over 5 seeds (`scripts/benchmark_toy.py`). The iVAE recovers the confounders well (MCC ≈ 0.97). The latents remove about 40 % of the spurious links, but a large gap to the oracle remains, and closing it is the first research problem. [docs/PIPELINE.md](docs/PIPELINE.md) explains why the gap exists and lists directions to explore.

## Conventions

* Code lives in `src/cei_ivae/`. Scripts and notebooks only *call* it, so keep logic out of notebooks.
* All randomness is seeded through the configs (`training.seed`, toy `--seed`).
* Graph adjacency convention: `A[i,j]=1, A[j,i]=0` means `i → j`; `A[i,j]=A[j,i]=1` means undirected.
* Never commit data from `data/raw/` or anything in `outputs/`.
* Run `pytest -q` before pushing.

## Origin of the code

`src/cei_ivae/models/ivae.py` and `metrics.py` are documented re-implementations of the official iVAE code (`ilkhem/iVAE`: `models/nets.py`, `metrics/mcc.py`). [docs/PIPELINE.md](docs/PIPELINE.md#relation-to-the-original-code-ivae-master) has the full mapping of what was kept, changed and dropped.
