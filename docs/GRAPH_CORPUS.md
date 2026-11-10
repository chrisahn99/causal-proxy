# Graph corpus: many datasets × many configurations → causal graphs

*Branch `pipeline/failure_modes`. A PDF version with figures is in [`docs/tutorial/graph_corpus_tutorial.pdf`](tutorial/graph_corpus_tutorial.pdf).*

## What it does

For every dataset you give it, and for every configuration of a **grid**, the pipeline:

1. picks the auxiliary variable(s) **u** and the latent dimension **k** with reproducible **strategies**;
2. trains an **iVAE** on (observed variables **x**, **u**);
3. runs **PC on [x, ẑ]**: the observed variables plus the iVAE latents, with the latents in an earlier tier, so that an observed variable can never cause a latent;
4. saves the **causal graph** and **all metadata** in its own folder, and adds a row to the **ledger**.

The end goal is to study *failure modes*: when a graph is far from the truth, and which signals predict it (properties of the data, choices of parameters, or their interaction). This pipeline only **produces** the graphs. Evaluation against ground truth is deliberately left to a later step. Everything that step will need is recorded: the ground-truth path and hash, the resolved choices, diagnostics and data descriptors.

```text
 datasets (csv)          grid (yaml)                         graph corpus
 ┌────────────┐   ┌──────────────────────────┐   ┌────────────────────────────────────┐
 │ cohort_A   │   │ aux:   top1:hetero, all  │   │ ledger.csv          one row / graph│
 │ cohort_B   │ × │ k:     elbo:1-6, pca:0.8 │ → │ datasets/<id>.json  dataset card   │
 │ synthetic… │   │ ivae:  base, small       │   │ graphs/<id>/<run>/  meta + graph   │
 └────────────┘   │ pc:    alpha .01 .05     │   └────────────────────────────────────┘
                  └──────────────────────────┘
```

---

## Quick start

```bash
source .venv/bin/activate                    # or: conda activate cei-ivae (see docs/INSTALL.md)

# 1. a synthetic corpus to play with (7 regimes, with ground truth)
python scripts/make_synthetic_corpus.py --out data/synthetic_corpus

# 2. look at what would run, without running anything
python scripts/run_graph_grid.py --data data/synthetic_corpus --grid configs/grids/quick.yaml --dry-run

# 3. run it (~30 s per dataset for the quick grid)
python scripts/run_graph_grid.py --data data/synthetic_corpus --grid configs/grids/quick.yaml --out results/graph_corpus

# 4. inspect the ledger
python scripts/ledger.py summary --out results/graph_corpus
```

Re-running the same command **only computes what is missing**. Each run has a deterministic id, so you can interrupt and relaunch freely, or extend a grid and rerun it.

---

## Feeding datasets

### Simplest: one CSV

```bash
python scripts/run_graph_grid.py --data my_data.csv
```

Column roles are **auto-detected**:

| column | role |
|---|---|
| `sample_id` / `id` / `sample` | id (ignored) |
| non-numeric, or numeric with ≤ 20 distinct values | **auxiliary candidate** (may be chosen as u) |
| other numeric columns | **observed variable** (a node of the graph) |

> ⚠️ A *continuous* metadata column (age, BMI, …) is numeric with many values, so auto-detection treats it as an observed variable. If it should be a u-candidate, say so (next sections).

The detected roles are printed (`roles: auto | u-candidates: [...]`) and stored in the dataset card.

### Choosing the u-candidates from the command line

```bash
python scripts/run_graph_grid.py --data my_data.csv --aux-candidates age diet sex
```

With explicit candidates, **every other numeric column** is an observed variable. Other flags: `--observed-prefix taxon_`, `--observed a b c`, `--id-column`, `--preprocessing clr`, `--max-observed 60`.

### Sidecar YAML (recommended for anything you'll rerun)

Put `my_data.yaml` next to `my_data.csv`. It is picked up automatically:

```yaml
name: cohort_A
id_column: sample_id
observed_regex: "^g__"                 # or observed_prefix / observed: [..]
aux_candidates: [age, sex, bmi, diet, antibiotics_6m]
continuous_aux: bins5                  # continuous u-candidates: raw (default) or binsK
preprocessing:                         # default: [{name: standardize}]
  - {name: filter_prevalence, min_prevalence: 0.1}
  - {name: clr, pseudocount: 0.5}
  - {name: standardize}
max_observed: 60                       # keep the 60 most variable observed variables
ground_truth: truth/cohort_A_truth.csv # synthetic data only; referenced (path + hash), never used
notes: "free text copied into the metadata"
```

### A folder or a manifest

```bash
python scripts/run_graph_grid.py --data data/corpus/              # every table in the folder (+ sidecars)
python scripts/run_graph_grid.py --data configs/datasets/example_manifest.yaml
```

A manifest is a YAML with a `datasets:` list of the same fields as a sidecar plus `path` (see `configs/datasets/example_manifest.yaml`). Paths are relative to the manifest.

**Dataset id** = `<name>-<first 8 hex of the file's sha256>`. If the file changes, the id changes, so old graphs are never mixed with new data.

---

## The grid: strategies, not arbitrary choices

Every axis of the grid is a list of **strategy strings**. A strategy is a *rule* that is resolved deterministically on each dataset: "the candidate that most modulates the variances", not "diet". The ledger stores both the rule (`aux_strategy`) and what it resolved to (`aux_columns`). Later analyses can then compare heuristics across datasets.

### Auxiliary variable u

| strategy | meaning | why |
|---|---|---|
| `none` | no u: plain VAE | control: non-identifiable baseline |
| `all` | all candidates | "use everything we have" |
| `each` | expands into one `col:<c>` per candidate | exhaustive single-variable sweep |
| `col:a+b` | explicit columns | a hypothesis from domain knowledge |
| `top<k>:hetero` | k candidates that most **modulate the variance** of x | the iVAE identifiability assumption |
| `top<k>:mi` | k candidates with highest **mutual information** with x | "most informative" |
| `top<k>:entropy` | k candidates with the most balanced levels | Theorem 1 needs ≥ k+1 segments |
| `top<k>:elbo` | k candidates whose probe iVAE has the best held-out ELBO | model-based selection |
| `bottom<k>:<score>` | the k *worst* candidates by a score | negative control |
| `random<k>` | k random candidates (seeded by dataset id + run seed) | random control |

Candidate scores are computed once per dataset and written to `datasets/<id>.json` (`aux_candidate_scores`).

### Latent dimension k

| strategy | meaning |
|---|---|
| `fixed:<k>` | k given |
| `elbo:<lo>-<hi>[@tol]` | probe iVAEs for each k; smallest k within `tol` (default 1 %) of the best held-out −ELBO |
| `active:<kmax>[@thr]` | probe iVAE with kmax latents; k = number of *active* units (KL > thr nats, default 0.05) |
| `pca:<frac>` | smallest k explaining `frac` of the variance |
| `kaiser` | number of correlation eigenvalues > 1 |
| `eigengap` | largest gap in the correlation spectrum |

k is clipped to [1, n_observed − 1]. Probe values (ELBO per k, KL per unit, eigenvalues) are stored in `meta.json → resolved.latent_details`.

### iVAE hyper-parameter presets

Built-in presets are `base`, `small`, `large`, `beta2`, `fixedvar`, `meanprior` and `fast`. The `fixed:`/`elbo:` latent strategies set `latent_dim`; everything else comes from the preset, merged on top of `base`. You can define your own presets in the grid:

```yaml
ivae: [base, deep_slow]
ivae_presets:
  deep_slow: {model: {hidden_dim: 128, n_layers: 4}, training: {lr: 0.0005, epochs: 600}}
```

The run id hashes the **content** of the preset. If you edit a preset, its runs get new ids and are recomputed.

### PC

```yaml
pc:
  alpha: [0.001, 0.01, 0.05]     # CI-test level
  indep_test: [fisherz]          # fisherz | kci | rcit | fastkci | ...
  use_tiers: [true]              # forbid observed -> latent
  max_k: [auto]                  # conditioning-set cap: auto = none if <= 20 nodes, 3 if <= 50, else 2
```

### Designs

| `design:` | what is run |
|---|---|
| `factorial` | every combination of every axis |
| `ofat` | one-factor-at-a-time around the baseline (the first value of each axis) |
| `random:N` | N configurations sampled from the factorial design (`design_seed`) |

`seeds: [0, 1, 2]` adds replicate runs. The seed drives iVAE initialisation, probes and `random<k>`.

### Provided grids

| file | design | runs / dataset* | use |
|---|---|---|---|
| `configs/grids/quick.yaml` | factorial | 36 | check a new dataset (~30 s) |
| `configs/grids/ofat.yaml` | ofat | 32 | sensitivity of each axis (~1 min) |
| `configs/grids/standard.yaml` | random:300 | 300 | corpus default (~10–20 min) |
| `configs/grids/full.yaml` | factorial | 16 848 | cluster only, with `--shard` |

\*with 4 u-candidates and 10–15 observed variables. Configurations that resolve to the same (u, k, preset, seed) **share one trained iVAE**, so the real cost is much lower than the run count suggests.

---

## Output layout

```text
results/graph_corpus/
├── ledger.csv                       one row per graph (append-only, file-locked)
├── datasets/<dataset_id>.json       roles, descriptors, u-candidate scores, ground-truth reference
├── grids/<grid>-<hash>.yaml         exact copy of each grid used
└── graphs/<dataset_id>/<run_id>/
    ├── meta.json                    config + resolved choices + diagnostics + timings + versions
    ├── graph.json                   the graph (canonical format)
    ├── adjacency.csv                the same graph as a labelled matrix
    └── latents.npz                  only if save_latents: true
```

### `graph.json`

```json
{"format": "cpdag-v1",
 "nodes": [{"name": "z1", "kind": "latent"}, {"name": "taxon_01", "kind": "observed"}, ...],
 "edges": [{"source": "z1", "target": "taxon_03", "type": "->"},
           {"source": "taxon_01", "target": "taxon_06", "type": "--"}]}
```

`->` is directed; `--` is an edge that PC could not orient (CPDAG). `adjacency.csv`: `A[i,j]=1, A[j,i]=0` means i → j; `A[i,j]=A[j,i]=1` means i — j.

```python
from cei_ivae.failure_modes import load_graph
g = load_graph("results/graph_corpus/graphs/<dataset_id>/<run_id>")          # all nodes
g_obs = load_graph(".../<run_id>", observed_only=True)                       # observed-variable graph
print(g_obs.edges())
```

### `meta.json` (main keys)

| key | content |
|---|---|
| `config` | the strategy strings of the run (aux, latent_dim, ivae, alpha, …) |
| `resolved` | chosen u columns + encoding, k, candidate scores / probe ELBOs that led to them, full iVAE configs, `max_k` |
| `diagnostics.ivae` | held-out −ELBO, best epoch, KL per latent unit, active units, latent correlations |
| `diagnostics.aux` | number of u-segments, smallest segment |
| `graph` | edge counts (observed–observed, latent–observed, directed, undirected) |
| `dataset` | id, path, sha256, n, p, ground-truth path |
| `software`, `timing`, `grid` | versions, seconds, grid name + hash |
| `status`, `error` | `ok` or `failed` (failures are kept: they are data too) |

### The ledger

```bash
python scripts/ledger.py summary  --out results/graph_corpus
python scripts/ledger.py show     --out results/graph_corpus --where "aux_strategy=='top1:hetero' and alpha==0.01"
python scripts/ledger.py failed   --out results/graph_corpus
python scripts/ledger.py rebuild  --out results/graph_corpus     # regenerate from meta.json files
```

In Python: `CorpusStore("results/graph_corpus").ledger()` returns a DataFrame. Columns include the strategies, the resolved u and k, n, p, edge counts, held-out ELBO, active units, timings and `run_dir`.

---

## Working as a team / on the cluster

* **Same corpus, several people:** ledger appends are file-locked. Run folders never collide, because ids are content hashes.
* **Merging corpora:** copy the `graphs/` and `datasets/` folders together, then run `python scripts/ledger.py rebuild`.
* **Parallel jobs:** `--shard i/n` processes a disjoint 1/n of the runs. Launch n jobs with i = 0…n−1:

  ```bash
  for i in 0 1 2 3; do python scripts/run_graph_grid.py --data data/corpus --grid configs/grids/standard.yaml --shard $i/4 & done; wait
  ```

* **Budget:** `--max-runs N` stops after N new runs. Rerun later to continue.

## Data descriptors recorded per dataset

`datasets/<id>.json → descriptors` stores candidate failure-mode signals:

* `n_samples`, `n_observed`, `n_over_p`
* `mean_abs_corr`, `max_abs_corr`, `frac_abs_corr_gt_0_3`
* `corr_condition_number`
* `mean_abs_skew`, `mean_excess_kurtosis`
* `frac_zeros_raw`

To add one, edit `describe_observed` in `src/cei_ivae/failure_modes/datasets.py`.

## Extending

| want to… | where |
|---|---|
| new u-score (e.g. HSIC with x) | `strategies.py`: a `score_*` function, add it to `AUX_SCORES` and `ScoreBook.score` |
| new latent-dim rule | `strategies.py::resolve_latent_dim` + `validate_latent_strategy` |
| new iVAE preset | `grid.py::BUILTIN_PRESETS`, or `ivae_presets:` in a grid |
| GES / LOAD instead of PC | a function returning a `CausalGraph` (see `causal/pc.py`), selected in `runner.py::execute_run` |
| new metadata field | `runner.py::execute_run` (`meta[...]`), plus `store.py::LEDGER_COLUMNS` / `ledger_row` for the ledger |
