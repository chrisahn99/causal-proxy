# data/

| folder | content | versioned? |
|---|---|---|
| `toy/` | synthetic dataset written by `python scripts/make_toy_data.py` (`toy_microbiome.csv` + `toy_microbiome_ground_truth.npz`) | no, it is regenerated deterministically |
| `raw/` | real cohort tables (abundances, metadata) | **never**: patient data stays out of git |
| `processed/` | any intermediate files you create | no |

See `../docs/ADDING_A_DATASET.md` for the expected table format.
