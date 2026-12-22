# Installation & Jupyter kernel setup

Pick **one** of the two routes below:

* **Route A** uses a plain Python virtual environment (`venv` + `pip`).
* **Route B** uses a conda / mamba environment.

Both give you the same result: an isolated environment with the `cei_ivae` package installed in editable mode, plus a Jupyter kernel called **`Python (cei-ivae)`**.

> **Python version: 3.10 to 3.14.** Python 3.11 is the safe default. The full test suite also passes on 3.14
> (macOS, December 2026). If a wheel is missing for a very recent version, use 3.11.

---

## 0. Get the code

```bash
git clone https://gitlab-student.centralesupelec.fr/popineau/2026-ivae.git
cd 2026-ivae
git checkout common-ground   # shared baseline of the paper experiments
```

All commands below are run **from the repository root**.

---

## Route A: `venv` + `pip`

### A.1 Have Python 3.11 available

| OS | How |
|---|---|
| macOS (Homebrew) | `brew install python@3.11`, which gives you `python3.11` |
| Ubuntu / Debian | `sudo apt install python3.11 python3.11-venv` |
| Windows | Install 3.11 from [python.org](https://www.python.org/downloads/), then use `py -3.11` |
| Any OS, no admin rights | Use Route B (conda) |

Check it with `python3.11 --version`.

### A.2 Create and activate the environment

macOS / Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

Your prompt should now start with `(.venv)`. The `.venv/` folder is git-ignored.

### A.3 Install the package and its dependencies

```bash
python -m pip install --upgrade pip
pip install -e ".[notebook,dev]"
```

What this command does:

* `-e` (editable) means that your edits in `src/cei_ivae/` take effect immediately, with no re-install needed.
* `[notebook,dev]` adds JupyterLab, ipykernel, nbconvert and pytest.
* As an alternative, `pip install -r requirements.txt && pip install -e .` gives the same result.

### A.4 Register the Jupyter kernel

```bash
python -m ipykernel install --user --name cei-ivae --display-name "Python (cei-ivae)"
```

---

## Route B: conda / mamba

If you don't have conda yet, install **Miniforge**: <https://github.com/conda-forge/miniforge>. It is a light conda distribution that uses conda-forge by default and includes `mamba`.

```bash
conda env create -f environment.yml        # or: mamba env create -f environment.yml (faster)
conda activate cei-ivae
python -m ipykernel install --user --name cei-ivae --display-name "Python (cei-ivae)"
```

`environment.yml` already installs this repository in editable mode (`pip: -e .`).

> **Don't `pip install torch` inside the conda env.** The env takes `pytorch` from conda-forge on purpose. If pip's torch is mixed with conda-forge numpy, two OpenMP runtimes get loaded and Python crashes on macOS with `OMP: Error #15`.

To update the environment after `environment.yml` changes:

```bash
conda env update -f environment.yml --prune
```

---

## Check that everything works (both routes)

```bash
python -c "import cei_ivae, causallearn, torch; print('ok', cei_ivae.__version__, torch.__version__)"
pytest -q                                            # ~10 s, all tests should pass
python scripts/make_toy_data.py                      # writes data/toy/
python scripts/run_pipeline.py --config configs/toy.yaml   # ~15 s on a laptop CPU
```

The last command prints something like:

```text
[ivae] MCC(true H, Ẑ) = 0.972
[causal] observed : 15 microbe-microbe edges | skeleton F1 0.45  SHD 15  spurious 10  missed 2
[causal] augmented: 9 microbe-microbe edges | skeleton F1 0.50  SHD 9  spurious 5  missed 3
```

## Open the demo notebook

```bash
jupyter lab notebooks/01_toy_pipeline_demo.ipynb
```

Then pick the kernel **Kernel → Change kernel → Python (cei-ivae)**.

**VS Code:** open the notebook, click *Select Kernel* (top right), then *Jupyter Kernel…* → **Python (cei-ivae)**. You can also choose *Python Environments…* → `.venv` / `cei-ivae`.

To re-run the whole notebook from the command line (for example to check that it still works after a change):

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_toy_pipeline_demo.ipynb
```

---

## GPU (optional)

The models in this project are small MLPs, so a laptop CPU is enough for the toy data and probably for most cohorts. For larger sweeps on an NVIDIA GPU, install the CUDA build of torch **after** the steps above. Pick the CUDA version that matches the machine from <https://pytorch.org/get-started/locally/>:

```bash
pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print(torch.cuda.is_available())"
```

On Route B, conda-forge's `pytorch` automatically picks a CUDA build on machines with an NVIDIA driver; check with the same `python -c` line.

With `training.device: auto`, the code uses CUDA when it is available. Apple-silicon MPS is opt-in (`device: mps`), because it is usually slower than the CPU for tiny networks.

## Running on a cluster (e.g. the Mésocentre)

Typical pattern: Route B in your home directory, then batch jobs.

```bash
module load anaconda3            # module name depends on the cluster: `module avail`
conda env create -f environment.yml
```

Then, in a job script `job.sh`:

```bash
#!/bin/bash
#SBATCH --job-name=ivae
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
##SBATCH --gres=gpu:1           # uncomment for a GPU partition
source activate cei-ivae          # or: conda activate cei-ivae
cd $SLURM_SUBMIT_DIR
python scripts/sweep_aux.py --config configs/toy.yaml --aux age_group,diet sex none --latent-dims 2 3 4 --seeds 0 1 2
```

Submit it with `sbatch job.sh`.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: cei_ivae` in the notebook | The notebook is using the wrong kernel. Select **Python (cei-ivae)**, or re-run the `ipykernel install` command from inside the activated environment. |
| `ModuleNotFoundError: cei_ivae` in a terminal | The environment isn't activated. Run `source .venv/bin/activate` or `conda activate cei-ivae`. |
| `pip` complains about `requires-python` | You are on Python 3.13+ or 3.9. Recreate the environment with 3.11. |
| The kernel is listed but dies at start | It points to a deleted environment. Run `jupyter kernelspec list`, then `jupyter kernelspec remove cei-ivae`, then register it again. |
| `OMP: Error #15 ... libomp.dylib already initialized` | pip's torch was mixed into a conda env. Run `pip uninstall torch`, then `conda install -c conda-forge pytorch`, or recreate the env from `environment.yml`. |
| Very slow PC with `indep_test: kci` | Kernel tests scale as O(n³). Set `causal.max_samples: 1000`. |

## Removing everything

```bash
jupyter kernelspec remove cei-ivae
rm -rf .venv                          # Route A
conda env remove -n cei-ivae          # Route B
```
