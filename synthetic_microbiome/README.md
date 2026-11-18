# Microbiome-inspired synthetic study (archived, self-contained)

This folder holds the first synthetic failure-mode study of the iVAE → PC pipeline (Nov 2026). Its data come
from a **microbiome-shaped SCM** (`cei_ivae.data.make_toy_microbiome`): taxa, hidden confounders that are
always root nodes, age × diet segments as `u`, and compositional counts with a CLR transform. Because of that
domain-specific design it is **not** the project's reference synthetic benchmark. The generic study, with
arbitrary SCMs, mechanisms and masking, lives in `src/cei_ivae/synthetic/` and `docs/SYNTHETIC_STUDY.md`.

What is here, and still runs (from the repository root):

| path | content |
|---|---|
| `scripts/` | corpus generation, pipeline runs, evaluation, analyses (alpha sweep, RCIT, cross-fitting, fixes, null proxies) |
| `smb/evaluate.py` | ground-truth evaluation for this SCM (moved out of `cei_ivae.failure_modes`) |
| `configs/` | the graph-corpus grids of this study |
| `docs/FAILURE_MODES_SYNTHETIC.md` | full write-up and the commands to reproduce it |
| `docs/report/` | PDF report (`failure_modes_report.pdf`) and methods note (`methods_for_students.pdf`) |
| `docs/failure_modes/` | figures and per-run metric tables |
| `tests/` | tests of `smb/evaluate.py` (`pytest synthetic_microbiome/tests`) |
| `data/`, `results/` | git-ignored: regenerated datasets and run outputs |

Findings that are likely to carry over to the generic study, and should be re-checked there:
* the pipeline sits at the level of naive PC;
* residual confounding needs a proxy correlated ≥ 0.999 with H;
* conditioning on any function of X over-conditions;
* MCC is not the latent metric that matters for PC (subspace R² is);
* PC that always conditions on the true H reaches F1 0.98, against 0.70 when H enters as ordinary nodes.
