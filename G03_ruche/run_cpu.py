"""Run from pipeline root: python G03_ruche/run_cpu.py [--dry-run] [--all]."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
from pathlib import Path
import torch
from cei_ivae.failure_modes import GridSpec, collect_specs, run_grid
from cei_ivae.failure_modes.datasets import load_dataset

p = argparse.ArgumentParser()
p.add_argument('--dry-run', action='store_true')
p.add_argument('--all', action='store_true')
a = p.parse_args()
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
base = Path(__file__).resolve().parent
specs = collect_specs([str(base / ('configs/all.yaml' if a.all else 'configs/first.yaml'))], {})
for spec in specs:
    ds = load_dataset(spec)
    assert ds.X.shape == (1000, 10), ds.X.shape
grid = GridSpec.from_yaml(str(base / 'configs/pilot_cpu.yaml'))
print('CPU only; 2 threads; X =', ds.X.shape, flush=True)
res = run_grid(specs, grid, str(base / 'results'), dry_run=a.dry_run, verbose=True)
print(res.to_string(index=False))
if not a.dry_run and ('status' not in res or (res['status'] == 'failed').any()):
    raise SystemExit('Failed run: inspect results/graphs/*/*/meta.json')
