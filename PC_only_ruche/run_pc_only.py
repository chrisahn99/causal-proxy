"""Observed-only PC baseline; run from the existing pipeline root."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import argparse
import csv
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import time
import traceback


def scores(pred, truth):
    tp = len(pred & truth)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(truth) if truth else 0.0
    return dict(tp=tp, fp=len(pred-truth), fn=len(truth-pred), precision=precision,
                recall=recall, f1=2*precision*recall/(precision+recall) if precision+recall else 0.0)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str)+'\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', choices=['B03', 'G03', 'P02', 'all'], required=True)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    import numpy as np
    from cei_ivae.causal.pc import run_pc
    from cei_ivae.failure_modes.datasets import collect_specs, load_dataset

    base = Path(__file__).resolve().parent
    root = base.parent
    plans = dict(B03=('B03_ruche/data/B03.csv', 2, (2700,100)),
                 G03=('G03_ruche/configs/all.yaml', None, (1000,10)),
                 P02=('P02_ruche/configs/reference.yaml', None, (10000,20)))
    versions = {}
    for package in ['causal-learn', 'numpy', 'scipy', 'pandas']:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = 'unknown'
    wrapper_hash = hashlib.sha256(inspect.getsource(run_pc).encode()).hexdigest()
    studies = list(plans) if args.study == 'all' else [args.study]
    failures = 0
    for study in studies:
        source, max_k, shape = plans[study]
        specs = collect_specs([str(root/source)], {})
        expected_count = 50 if study == 'G03' else 1
        if len(specs) != expected_count:
            raise ValueError(f'{study}: expected {expected_count} datasets, got {len(specs)}')
        summary = []
        for spec in specs:
            directory = None
            meta = {}
            try:
                ds = load_dataset(spec)
                if ds.X.shape != shape or not np.isfinite(ds.X).all() or (ds.X.std(axis=0) == 0).any():
                    raise ValueError(f'Invalid data: {ds.X.shape}; expected finite, nonconstant {shape}')
                if study == 'B03' and ds.observed != ['gene_'+str(i) for i in range(100)]:
                    raise ValueError('B03: unexpected observed columns; check B03.yaml is present')
                if study == 'G03' and ds.observed != ['x'+str(i) for i in range(10)]:
                    raise ValueError('G03: unexpected observed columns')
                truth_path = Path(spec.ground_truth) if spec.ground_truth else None
                if truth_path is None or not truth_path.is_file():
                    raise ValueError('Missing ground truth; restore the dataset YAML and reference CSV')
                with truth_path.open(newline='') as f:
                    truth = {(r['source'], r['target']) for r in csv.DictReader(f)}
                observed = set(ds.observed)
                if any(a not in observed or b not in observed or a == b for a,b in truth):
                    raise ValueError('Ground truth incompatible with observed columns')
                config = dict(method='PC_observed_only', alpha=0.01, indep_test='fisherz', stable=True,
                              max_k=max_k, tiers=None, latent_dim=0, aux_columns=[],
                              preprocessing=spec.preprocessing, observed=ds.observed,
                              data_sha256=ds.sha256, truth_sha256=hashlib.sha256(truth_path.read_bytes()).hexdigest(),
                              versions=versions, wrapper_sha256=wrapper_hash)
                run_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
                directory = base/'results'/study/'graphs'/ds.dataset_id/run_id
                print(f'{study} {ds.dataset_id}: X={ds.X.shape}; PC on X only; max_k={max_k}; output={directory}', flush=True)
                if args.dry_run:
                    continue
                directory.mkdir(parents=True, exist_ok=True)
                meta = dict(status='running', dataset_id=ds.dataset_id, run_id=run_id, config=config,
                            note='max_k is passed through the existing project wrapper; enforcement depends on installed causal-learn.')
                meta_path = directory/'meta.json'
                if meta_path.exists() and json.loads(meta_path.read_text()).get('status') == 'ok' and all(
                        (directory/name).is_file() for name in ['graph.json','adjacency.csv','evaluation.json']):
                    report = json.loads((directory/'evaluation.json').read_text())
                    print('  skipped: existing successful baseline', flush=True)
                else:
                    write_json(meta_path, meta)
                    start = time.perf_counter()
                    # No U, no latent extraction, no autoencoder, no latent-to-observed tiers.
                    g = run_pc(ds.X, ds.observed, alpha=0.01, indep_test='fisherz',
                               stable=True, max_k=max_k, tiers=None, show_progress=False)
                    edges = [dict(source=a, target=b, type=t) for a,b,t in g.edges()]
                    write_json(directory/'graph.json', dict(format='cpdag-v1',
                        nodes=[dict(name=n,kind='observed') for n in ds.observed], edges=edges))
                    with (directory/'adjacency.csv').open('w',newline='') as f:
                        w = csv.writer(f,lineterminator='\n')
                        w.writerow(['', *g.names])
                        for name,row in zip(g.names,g.adj):
                            w.writerow([name,*map(int,row)])
                    skeleton = {frozenset((e['source'],e['target'])) for e in edges}
                    directed = {(e['source'],e['target']) for e in edges if e['type']=='->'}
                    report = dict(run=str(directory), skeleton=scores(skeleton,{frozenset(e) for e in truth}),
                        directed=scores(directed,truth), undirected_edges=sum(e['type']=='--' for e in edges),
                        note='Same evaluation as previous experiments: latent nodes absent; unresolved arrows count as directed misses. Not a CPDAG-equivalence score.')
                    write_json(directory/'evaluation.json',report)
                    meta.update(status='ok',runtime_s=time.perf_counter()-start,pc_info=g.info)
                    write_json(meta_path,meta)
                print(json.dumps(report,indent=2),flush=True)
                summary.append(dict(dataset_id=ds.dataset_id,run_id=run_id,
                    **{f'{kind}_{metric}':report[kind][metric] for kind in ['skeleton','directed']
                       for metric in ['precision','recall','f1']},undirected_edges=report['undirected_edges']))
            except Exception:
                failures += 1
                error = traceback.format_exc()
                print(error,flush=True)
                if directory is not None:
                    meta.update(status='failed',error=error)
                    write_json(directory/'meta.json',meta)
        if summary:
            with (base/'results'/study/'summary.csv').open('w',newline='') as f:
                w = csv.DictWriter(f,fieldnames=list(summary[0]),lineterminator='\n')
                w.writeheader()
                w.writerows(summary)
        print(f'{study}: {len(summary)} successful results; dry_run={args.dry_run}',flush=True)
    if failures:
        raise SystemExit(f'{failures} failed datasets; inspect log and meta.json')


if __name__ == '__main__':
    main()
