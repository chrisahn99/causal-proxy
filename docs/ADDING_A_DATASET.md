# Plugging in a new dataset

The pipeline is **dataset-agnostic**. A new cohort needs only a table and a YAML config, with no code change.

## 1. Expected data format

Rows are samples; columns are taxa and metadata. CSV, TSV or parquet are accepted. The format is detected from the extension.

**Option 1: one table**

| sample_id | g__Bacteroides | g__Prevotella | … | age | sex | diet |
|---|---|---|---|---|---|---|
| S001 | 1532 | 0 | … | 34 | F | omnivore |

**Option 2: two tables joined on an id column**

* `abundances.csv` contains `sample_id` plus the taxa.
* `metadata.csv` contains `sample_id` plus age, sex, diet, ….

Put the files in `data/raw/`. That folder is git-ignored: **never commit patient data**.

## 2. Write the config

```bash
cp configs/template_real_data.yaml configs/my_cohort.yaml
```

Then edit the `data:` section:

```yaml
data:
  path: data/raw/abundances.csv
  metadata_path: data/raw/metadata.csv   # null if everything is in one table
  id_column: sample_id
  feature_regex: "^g__"                  # OR feature_prefix: "taxon_"  OR feature_columns: [...]
  aux:
    - {column: age, type: continuous, bins: 5}   # 5 quantile bins -> one-hot
    - {column: diet, type: categorical}
  aux_combine: false                     # true = one-hot of the crossed segments (age_bin x diet)
  preprocessing:
    - {name: filter_prevalence, min_prevalence: 0.1}   # drop taxa present in < 10% of samples
    - {name: clr, pseudocount: 0.5}                    # compositional -> real space
    - {name: standardize}
```

### Preprocessing steps available

| name | args | what |
|---|---|---|
| `filter_prevalence` | `min_prevalence`, `min_abundance` | keep taxa that are present often enough |
| `closure` | – | rows sum to 1 (relative abundances) |
| `clr` | `pseudocount` | centred log-ratio |
| `log1p` | – | log(1 + x) |
| `standardize` | – | zero mean, unit variance per taxon |

### Auxiliary-variable types

| spec | encoding |
|---|---|
| `{column: diet, type: categorical}` | one-hot |
| `{column: age, type: continuous}` | standardised scalar |
| `{column: age, type: continuous, bins: 5}` | quantile bins, then one-hot |
| `aux: []` | no u: plain (non-identifiable) VAE, the baseline |

A quick sanity check, in Python:

```python
from cei_ivae.data import describe_auxiliary, load_table
describe_auxiliary(load_table("data/raw/metadata.csv"), [{"column": "diet"}])
```

Rule of thumb from the theory: you want **at least `latent_dim + 1` distinct values / segments of u**, each with enough samples (≳ 50) to estimate a variance.

## 3. Run

```bash
python scripts/run_pipeline.py --config configs/my_cohort.yaml --run-name cohort_v1
```

`--set` overrides any config entry without editing the file:

```bash
python scripts/run_pipeline.py --config configs/my_cohort.yaml --run-name cohort_k3 \
    --set model.latent_dim=3 causal.alpha=0.001
```

## 4. Choose u and the number of latents

There is no ground truth on real data. Compare the **held-out negative ELBO** (lower is better) across hypotheses and seeds:

```bash
python scripts/sweep_aux.py --config configs/my_cohort.yaml \
    --aux age,diet diet age sex none --latent-dims 2 3 5 8 --seeds 0 1 2
```

## 5. Use the latents elsewhere

`outputs/<run>/latents.csv` (`sample_id, z1, …, zk`) is the representation to feed into any other tool: GES, LOAD / b-LOAD, R packages, and so on. `scripts/run_causal_discovery.py --latents <file>` accepts latents produced by any method.

## 6. Scaling notes

* **Many taxa (100+):** set `causal.max_k: 2` or `3` to limit the size of conditioning sets, and consider aggregating to genus level.
* **Kernel CI tests** (`indep_test: kci`) are O(n³). Set `causal.max_samples: 1000`.
* **Larger models:** raise `model.hidden_dim` and lower `training.lr`. Watch the validation curve in `figures/training.png`.
