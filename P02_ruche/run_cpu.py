"""Run from the pipeline root. Existing successful configurations are reused."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from cei_ivae.failure_modes import GridSpec, collect_specs, run_grid
from cei_ivae.failure_modes.datasets import load_dataset

p = argparse.ArgumentParser()
p.add_argument('--dry-run', action='store_true')
p.add_argument('--pooled', action='store_true', help='Exploratory intervention-regime auxiliary experiment')
p.add_argument('--compare', action='store_true', help='Seeds 0,1,2; pooled mode compares aux all/none')
a = p.parse_args()
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
base = Path(__file__).resolve().parent
mode = 'pooled' if a.pooled else 'reference'
specs = collect_specs([str(base / f'configs/{mode}.yaml')], {})
ds = load_dataset(specs[0])
validation = json.loads((base / 'data/validation.json').read_text())
expected = (validation[f'{mode}_rows'], len(validation['observed']))
assert ds.X.shape == expected, (ds.X.shape, expected)
assert ds.observed == validation['observed'], ds.observed
assert np.isfinite(ds.X).all() and (ds.X.std(axis=0) > 0).all()
assert ds.aux_candidates == (['regime'] if a.pooled else [])
grid = GridSpec.from_yaml(str(base / f'configs/{mode}_{"compare" if a.compare else "pilot"}.yaml'))
print(f'CPU only; 2 threads; mode={mode}; X={ds.X.shape}', flush=True)
if a.pooled:
    print('EXPLORATORY: regimes intervene directly on observed nodes; pooled PC is not an intervention-aware estimator.', flush=True)
res = run_grid(specs, grid, str(base / 'results'), dry_run=a.dry_run, verbose=True)
print(res.to_string(index=False))
if not a.dry_run and ('status' not in res or (res['status'] == 'failed').any()):
    raise SystemExit('Failed run: inspect results/graphs/*/*/meta.json')
