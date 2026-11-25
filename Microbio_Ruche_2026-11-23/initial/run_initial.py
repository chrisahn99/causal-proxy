"""Recover Paul's graph corpus, then run matched PC and auxiliary-variable controls."""

import argparse
import contextlib
import csv
import hashlib
import importlib.metadata
import inspect
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile
from dataclasses import replace


STUDIES = {
    # Origin in Paul's checkout, input, original fitting grid, expected shape, count
    'B03': ('B03_ruche', 'data/B03.csv', 'configs/compare_cpu.yaml', (2700, 100), 1),
    'G03': ('G03_ruche', 'configs/all.yaml', 'configs/pilot_cpu.yaml', (1000, 10), 50),
    'P02_reference': ('P02_ruche', 'configs/reference.yaml', 'configs/reference_compare.yaml', (10000, 20), 1),
    'P02_pooled': ('P02_ruche', 'configs/pooled.yaml', 'configs/pooled_compare.yaml', (26000, 20), 1),
}
STAGES = {'b03-baseline': 'B03', 'b03-pilot': 'B03', 'b03-sweep': 'B03',
          'g03-baseline': 'G03', 'p02-baseline': 'P02_reference', 'p02-pooled': 'P02_pooled'}
PERM_SEED = 94117
PERM_COL = f'cell_type_permuted_{PERM_SEED}'
ALPHAS = (0.001, 0.01, 0.05)
BLOCKS = list(itertools.product(('all', 'none', 'permuted'), (2, 1, 4), (0, 1, 2)))
FILES = ('meta.json', 'adjacency.csv', 'graph.json', 'evaluation.json')
INDEX_FIELDS = ('cohort', 'dataset_id', 'run_id', 'origin', 'method', 'aux', 'k', 'seed', 'alpha',
                'tiers', 'fit_id', 'state', 'directory', 'graph', 'evaluation', 'latents', 'problem')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _hash_stream(stream)


def _hash_stream(stream):
    value = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        value.update(block)
    return value.hexdigest()


def json_data(path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream)


@contextlib.contextmanager
def atomic_text(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    try:
        with tmp.open('x', encoding='utf-8', newline='') as stream:
            yield stream
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path, value):
    with atomic_text(path) as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, default=str)
        stream.write('\n')


@contextlib.contextmanager
def locked(path):
    """Kernel releases the lock on normal exit and after a Slurm timeout."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        if os.name == 'posix':
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        elif os.name == 'nt':
            import msvcrt
            if stream.tell() == 0:
                stream.write(b'0')
                stream.flush()
            stream.seek(0)
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.2)
        yield


def checkout_commit(repo):
    proc = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    return proc.stdout.strip() if proc.returncode == 0 else 'unknown'


def require_repo(repo):
    files = ['PC_only_ruche/run_pc_only.py', 'src/cei_ivae/failure_modes/runner.py',
             'B03_ruche/configs/compare_cpu.yaml', 'G03_ruche/configs/all.yaml', 'P02_ruche/configs/pooled.yaml']
    missing = [p for p in files if not (repo / p).is_file()]
    if missing:
        raise ValueError(f'Checkout de Paul incomplet ({repo}): {", ".join(missing)}')


def audit(repo, out):
    log_files = sorted((repo / 'logs').glob('*.log'))
    logged = {}
    for path in log_files:
        lines = path.read_text(encoding='utf-8', errors='replace')
        logged[path.name] = {
            'computed_ids': re.findall(r'^\s*\[\d+/\d+\]\s+([a-f0-9]{12})\s+ok\b', lines, re.M),
            'skipped_ids': re.findall(r'^\S+\s+([a-f0-9]{12})\s+skipped\b', lines, re.M),
            'exit_status': re.findall(r'Exit status:\s*(\d+)', lines),
        }
    unique_logged = set().union(*(x['computed_ids'] for x in logged.values()))
    inventory = {}
    data_missing = []
    for cohort, (parent, _, _, _, _) in STUDIES.items():
        prefix = {'B03': 'B03_SERGIO_DS1-', 'G03': 'G03_', 'P02_reference': 'P02_reference-',
                  'P02_pooled': 'P02_pooled-'}[cohort]
        dataset_names = {'B03': ['B03'], 'G03': [f'G03_{i:02d}' for i in range(1, 51)],
                         'P02_reference': ['P02_reference'], 'P02_pooled': ['P02_pooled']}[cohort]
        for name in dataset_names:
            data_file = Path(parent, 'data', f'{name}.csv')
            if not (repo / data_file).is_file():
                data_missing.append(data_file.as_posix())
        locations = [(repo, repo / parent / 'results', 'checkout')]
        if cohort != 'P02_pooled':
            locations.append((repo, repo / 'PC_only_ruche' / 'results' / cohort.split('_')[0], 'checkout'))
        locations.append((out, out / 'corpus' / cohort, 'pack'))
        for base, root, origin in locations:
            for directory in sorted((root / 'graphs').glob(f'{prefix}*/*')):
                if not directory.is_dir() or directory.name.startswith('.'):
                    continue
                key = cohort, directory.parent.name, directory.name
                row = {'cohort': cohort, 'dataset_id': key[1], 'run_id': key[2], 'origin': origin,
                       'directory': directory.relative_to(base).as_posix(), 'state': 'incomplete'}
                try:
                    meta = json_data(directory / 'meta.json')
                    cfg, res = meta['config'], meta.get('resolved', {})
                    observed = cfg.get('method') == 'PC_observed_only'
                    link = meta.get('pack', {}).get('fit_id', '')
                    k = res.get('latent_dim', cfg.get('latent_dim', 0))
                    required = list(FILES)
                    if not observed and not link:
                        required.append('latents.npz')
                    absent = [f for f in required if not (directory / f).is_file()]
                    row.update(method='PC_X' if observed else 'PC_XZ', aux=cfg.get('aux', 'none'), k=k,
                               seed=cfg.get('seed', ''), alpha=cfg.get('alpha'), tiers=cfg.get('use_tiers', ''),
                               fit_id=link or ('' if observed else key[2]), state=meta.get('status'),
                               problem=', '.join(absent))
                    if absent and row['state'] == 'ok':
                        row['state'] = 'incomplete'
                    for label, name in [('graph', 'graph.json'), ('evaluation', 'evaluation.json'), ('latents', 'latents.npz')]:
                        artifact = directory / name
                        if label == 'latents' and link:
                            artifact = directory.parent / link / name
                            if not artifact.is_file():
                                row.update(state='incomplete', problem='fit missing: ' + link)
                        if artifact.is_file():
                            row[label] = artifact.relative_to(base).as_posix()
                except (OSError, ValueError, KeyError, TypeError) as error:
                    row['problem'] = str(error)
                old = inventory.get(key)
                if not old or row['state'] == 'ok' or old['state'] != 'ok':
                    inventory[key] = row
    rows = [inventory[k] for k in sorted(inventory)]
    with atomic_text(out / 'index.csv') as stream:
        writer = csv.DictWriter(stream, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    counts = {}
    for cohort in STUDIES:
        valid = [r for r in rows if r['cohort'] == cohort and r['state'] == 'ok']
        counts[cohort] = {'complete_on_disk': len(valid), 'in_pack': sum(r['origin'] == 'pack' for r in valid),
                          'incomplete_or_failed': sum(r['cohort'] == cohort and r['state'] != 'ok' for r in rows)}
    snapshot = dict(checkout_commit=checkout_commit(repo), unique_computed_ids_in_logs=len(unique_logged),
                    by_cohort=counts, missing_input_tables=data_missing, logs=logged)
    save_json(out / 'audit.json', snapshot)
    print(f'{len(log_files)} logs; {len(unique_logged)} runs distincts calculés dans les logs.')
    for cohort, values in counts.items():
        print(f'{cohort}: {values["complete_on_disk"]} graphes complets sur disque, dont {values["in_pack"]} dans le pack.')
    if data_missing:
        print(f'{len(data_missing)} matrices absentes du checkout. Consulter audit.json et lancer la préparation du kit.')
    print(out / 'index.csv')


def validated_graph(directory, ds, cfg, is_fit):
    """Reject stale/partial historical runs, including incompatible row or column order."""
    import numpy as np
    meta = json_data(directory / 'meta.json')
    if meta.get('status') != 'ok' or meta.get('run_id') != directory.name or meta['config'] != cfg:
        raise ValueError('status, run ID or configuration mismatch')
    if meta.get('dataset', {}).get('sha256', cfg.get('data_sha256')) != ds.sha256:
        raise ValueError('input data hash mismatch')
    graph = json_data(directory / 'graph.json')
    observed = [n['name'] for n in graph['nodes'] if n['kind'] == 'observed']
    nodes = [n['name'] for n in graph['nodes']]
    latent = [n['name'] for n in graph['nodes'] if n['kind'] == 'latent']
    if observed != ds.observed or len(set(nodes)) != len(nodes) or len(latent) + len(observed) != len(nodes):
        raise ValueError('graph nodes inconsistent with data or kinds')
    positions = {name: i for i, name in enumerate(nodes)}
    target = np.zeros((len(nodes), len(nodes)), dtype=int)
    for edge in graph['edges']:
        i, j = positions[edge['source']], positions[edge['target']]
        if i == j or edge['type'] not in ('->', '--') or target[i, j] or target[j, i]:
            raise ValueError('invalid edge in graph.json')
        target[i, j] = 1
        if edge['type'] == '--':
            target[j, i] = 1
    with (directory / 'adjacency.csv').open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        if next(reader)[1:] != nodes:
            raise ValueError('adjacency column order mismatch')
        rows = list(reader)
        if [r[0] for r in rows] != nodes or not np.array_equal(np.array([r[1:] for r in rows], dtype=int), target):
            raise ValueError('adjacency matrix inconsistent with graph')
    if is_fit:
        with np.load(directory / 'latents.npz', allow_pickle=False) as archive:
            z = archive['Z']
            if z.shape != (len(ds.X), len(latent)) or not np.isfinite(z).all():
                raise ValueError('invalid saved latent matrix')
        if latent != meta['resolved']['latent_names'] or len(latent) != meta['resolved']['latent_dim']:
            raise ValueError('latent order or dimension mismatch')
    return meta, graph


def usable(directory, ds, cfg, is_fit, require_evaluation=False):
    if not directory.is_dir():
        return False
    try:
        validated_graph(directory, ds, cfg, is_fit)
        if require_evaluation:
            report = json_data(directory / 'evaluation.json')
            if not all('f1' in report[k] for k in ('skeleton', 'directed')):
                raise ValueError('missing evaluation fields')
        return True
    except (OSError, ValueError, KeyError, TypeError, EOFError, IndexError, StopIteration, ArithmeticError, zipfile.BadZipFile) as error:
        print(f'Incomplet/incompatible: {directory}: {error}', flush=True)
        return False


def evaluation(directory, dataset, scores):
    with Path(dataset.spec.ground_truth).open(encoding='utf-8', newline='') as stream:
        truth = {(r['source'], r['target']) for r in csv.DictReader(stream)}
    observed = set(dataset.observed)
    if not truth or any(a == b or a not in observed or b not in observed for a, b in truth):
        raise ValueError('ground truth incompatible with observed nodes')
    graph = json_data(directory / 'graph.json')
    edges = [e for e in graph['edges'] if e['source'] in observed and e['target'] in observed]
    skeleton = {frozenset((e['source'], e['target'])) for e in edges}
    directed = {(e['source'], e['target']) for e in edges if e['type'] == '->'}
    save_json(directory / 'evaluation.json', dict(
        run_id=directory.name, target='observed_nodes', truth_sha256=digest(Path(dataset.spec.ground_truth)),
        skeleton=scores(skeleton, {frozenset(edge) for edge in truth}), directed=scores(directed, truth),
        undirected_edges=sum(e['type'] == '--' for e in edges)))


def produce(out, cohort, ds, rid, cfg, is_fit, legacy, build, scores, fit_id=None):
    destination = out / 'corpus' / cohort / 'graphs' / ds.dataset_id / rid
    key = Path(cohort, ds.dataset_id, rid)
    with locked(out / '.locks' / key.with_suffix('.lock')):
        if usable(destination, ds, cfg, is_fit, True):
            return destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Same filesystem as the final run; publish an entire run at once.
        with tempfile.TemporaryDirectory(prefix='.staging-', dir=destination.parent) as work:
            staging = Path(work) / rid
            staging.mkdir()
            try:
                if legacy and usable(legacy, ds, cfg, is_fit):
                    for name in ('meta.json', 'graph.json', 'adjacency.csv', 'latents.npz'):
                        if (legacy / name).is_file():
                            shutil.copyfile(legacy / name, staging / name)
                    source = 'checkout'
                else:
                    build(staging)
                    source = 'calculated'
                meta, _ = validated_graph(staging, ds, cfg, is_fit)
                meta['pack'] = {**meta.get('pack', {}), 'origin': source,
                                'fit_id': fit_id, 'run_directory': f'graphs/{ds.dataset_id}/{rid}'}
                save_json(staging / 'meta.json', meta)
                evaluation(staging, ds, scores)
                if destination.exists():
                    backup = out / 'incomplete' / key.parent / f'{rid}-{uuid.uuid4().hex}'
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(destination, backup)
                os.replace(staging, destination)
                print(f'{cohort} {ds.dataset_id} {rid}: {source}', flush=True)
            except Exception as error:
                import traceback
                save_json(out / 'failures' / key / f'{uuid.uuid4().hex}.json',
                          {'config': cfg, 'error': str(error), 'traceback': traceback.format_exc(),
                           'slurm_job_id': os.environ.get('SLURM_JOB_ID')})
                raise
    return destination


def capture_inputs(out, cohort, ds, grid_path):
    root = out / 'corpus' / cohort / 'datasets' / ds.dataset_id
    with locked(out / '.locks' / cohort / f'{ds.dataset_id}-inputs.lock'):
        truth = Path(ds.spec.ground_truth)
        signature = dict(dataset_id=ds.dataset_id, data_sha256=ds.sha256, truth_sha256=digest(truth),
                         original_grid_sha256=digest(grid_path), observed=ds.observed,
                         aux_candidates=ds.aux_candidates, preprocessing=ds.spec.preprocessing,
                         n=len(ds.X), p=len(ds.observed), auxiliary_control_seed=PERM_SEED if cohort == 'B03' else None)
        if (root / 'input.json').is_file() and json_data(root / 'input.json') != signature:
            raise ValueError(f'Les entrées diffèrent de {root / "input.json"}. Utiliser un autre répertoire de sorties.')
        root.mkdir(parents=True, exist_ok=True)
        # Last write is the complete input stamp. Concurrent graphs may share this directory.
        for src, filename in [(truth, 'truth.csv'), (grid_path, 'original_grid.yaml')]:
            if not (root / filename).is_file() or digest(root / filename) != digest(src):
                tmp = root / f'.{filename}.{uuid.uuid4().hex}.tmp'
                shutil.copyfile(src, tmp)
                os.replace(tmp, root / filename)
        if cohort == 'B03' and not (root / 'auxiliary_control.csv').is_file():
            labels = shuffled_labels(ds)
            with atomic_text(root / 'auxiliary_control.csv') as stream:
                writer = csv.writer(stream)
                writer.writerow(['sample_id', 'cell_type', PERM_COL])
                writer.writerows(zip(ds.frame['sample_id'], ds.frame['cell_type'], labels))
        save_json(root / 'input.json', signature)


def shuffled_labels(ds):
    import numpy as np
    return np.random.default_rng(PERM_SEED).permutation(ds.frame['cell_type'].to_numpy())


def core_environment(repo, out):
    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[var] = os.environ.get('SLURM_CPUS_PER_TASK', '2')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path.insert(0, str(repo / 'src'))
    import torch
    import cei_ivae
    import importlib.util
    # Paul's existing PC-only script contains the evaluation definition used in the original pilot.
    spec = importlib.util.spec_from_file_location('paul_pc_only', repo / 'PC_only_ruche' / 'run_pc_only.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if Path(cei_ivae.__file__).resolve().parent != (repo / 'src' / 'cei_ivae').resolve():
        raise RuntimeError('Le module cei_ivae importé ne provient pas du checkout demandé.')
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '2')))
    torch.set_num_interop_threads(1)
    packages = {p: importlib.metadata.version(p) for p in ('torch', 'causal-learn', 'numpy', 'scipy', 'pandas', 'scikit-learn', 'PyYAML')}
    code = {p.relative_to(repo).as_posix(): digest(p) for p in sorted((repo / 'src' / 'cei_ivae').rglob('*.py'))}
    code['PC_only_ruche/run_pc_only.py'] = digest(repo / 'PC_only_ruche' / 'run_pc_only.py')
    snapshot = dict(commit=checkout_commit(repo), packages=packages, source_files=code,
                    executable=sys.executable, python=sys.version.split()[0], runner_sha256=digest(Path(__file__)))
    with locked(out / '.locks' / 'environment.lock'):
        path = out / 'environment.json'
        if path.is_file():
            recorded = json_data(path)
            keys = ('packages', 'python', 'source_files', 'runner_sha256')
            if any(recorded.get(k) != snapshot[k] for k in keys):
                raise ValueError('Sources ou versions modifiées depuis environment.json. Choisir un nouveau dossier de résultats.')
        else:
            save_json(path, snapshot)
    return module.scores, packages


class Study:
    def __init__(self, cohort, repo, out, ds, grid, scores, packages):
        self.cohort, self.repo, self.out, self.ds, self.grid = cohort, repo, out, ds, grid
        self.scores, self.packages = scores, packages
        self.parent = repo / STUDIES[cohort][0]
        self.completed = []

    def record(self, path):
        self.completed.append(path.relative_to(self.out).as_posix())
        return path

    def observed(self, alpha=0.01):
        import numpy as np
        from cei_ivae.causal.pc import run_pc
        from cei_ivae.failure_modes.store import write_graph
        ds = self.ds
        # Same configuration and run id as Paul's observed-only runner.
        versions = {p: self.packages[p] for p in ('causal-learn', 'numpy', 'scipy', 'pandas')}
        cfg = dict(method='PC_observed_only', alpha=alpha, indep_test='fisherz', stable=True,
                   max_k=2 if self.cohort == 'B03' else None, tiers=None, latent_dim=0, aux_columns=[],
                   preprocessing=ds.spec.preprocessing, observed=ds.observed, data_sha256=ds.sha256,
                   truth_sha256=digest(Path(ds.spec.ground_truth)), versions=versions,
                   wrapper_sha256=hashlib.sha256(inspect.getsource(run_pc).encode()).hexdigest())
        rid = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
        old = self.repo / 'PC_only_ruche' / 'results' / self.cohort.split('_')[0] / 'graphs' / ds.dataset_id / rid

        def calculate(staging):
            if not np.isfinite(ds.X).all() or (ds.X.std(axis=0) == 0).any():
                raise ValueError('non-finite or constant observed data')
            g = run_pc(ds.X, ds.observed, alpha=alpha, indep_test='fisherz', stable=True, max_k=cfg['max_k'],
                       tiers=None, show_progress=False)
            write_graph(g, staging, {n: 'observed' for n in ds.observed})
            save_json(staging / 'meta.json', dict(status='ok', dataset_id=ds.dataset_id, run_id=rid,
                                                  config=cfg, pc_info=g.info))

        return self.record(produce(self.out, self.cohort, ds, rid, cfg, False, old, calculate, self.scores))

    def fit(self, aux, k, seed):
        from cei_ivae.failure_modes.grid import RunSpec, run_id
        from cei_ivae.failure_modes.runner import DatasetContext, execute_run, _software
        from cei_ivae.failure_modes.store import CorpusStore
        ds = self.ds
        if aux == 'permuted':
            import pandas as pd
            labels = shuffled_labels(ds)
            if not pd.Series(labels).value_counts().equals(ds.frame['cell_type'].value_counts().reindex(pd.Series(labels).value_counts().index)):
                raise ValueError('permutation changed cell-type frequencies')
            ds = replace(ds, frame=ds.frame.assign(**{PERM_COL: labels}), aux_candidates=[PERM_COL],
                         aux_types={PERM_COL: ds.aux_types['cell_type']})
            aux = 'col:' + PERM_COL
        rs = RunSpec(aux=aux, latent_dim=f'fixed:{k}', ivae=self.grid.ivae[0], alpha=0.01, indep_test='fisherz',
                     use_tiers=True, max_k=self.grid.max_k[0], seed=seed)
        rid = run_id(ds.dataset_id, rs, self.grid)
        legacy = self.parent / 'results' / 'graphs' / ds.dataset_id / rid

        def calculate(staging):
            with tempfile.TemporaryDirectory(dir=staging.parent, prefix='.train-') as fit_tmp:
                store = CorpusStore(fit_tmp)
                ctx = DatasetContext(ds, self.grid)
                data = dict(id=ds.dataset_id, name=ds.name, sha256=ds.sha256, n_samples=len(ds.X),
                            n_observed=len(ds.observed), path=Path(ds.spec.path).name,
                            ground_truth=Path(ds.spec.ground_truth).name)
                info = dict(name=self.grid.name, design='factorial', hash=hashlib.sha1(
                    json.dumps(self.grid.to_dict(), sort_keys=True, default=str).encode()).hexdigest()[:8])
                result = execute_run(ctx, rs, rid, store, info, data, _software())
                if result['status'] != 'ok':
                    raise RuntimeError(result.get('traceback') or result.get('error'))
                for name in ('meta.json', 'graph.json', 'adjacency.csv', 'latents.npz'):
                    shutil.copyfile(store.run_dir(ds.dataset_id, rid) / name, staging / name)

        return self.record(produce(self.out, self.cohort, ds, rid, rs.to_dict(), True, legacy, calculate, self.scores))

    def replay_pc(self, fit, alpha, tiers):
        """Use the *same bytes* of Z for every alpha/tier comparison within a fit."""
        import numpy as np
        from cei_ivae.causal import CausalConfig, discover
        from cei_ivae.failure_modes.store import write_graph
        src = json_data(fit / 'meta.json')
        cfg = {**src['config'], 'alpha': alpha, 'use_tiers': tiers}
        if cfg == src['config']:
            return self.record(fit)
        fit_hash = digest(fit / 'latents.npz')
        identity = dict(fit_id=fit.name, latent_file_sha256=fit_hash, config=cfg, data_sha256=self.ds.sha256)
        rid = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
        ds, resolved = self.ds, src['resolved']

        def calculate(staging):
            with np.load(fit / 'latents.npz', allow_pickle=False) as archive:
                z = archive['Z']
            pc_cfg = CausalConfig(alpha=alpha, indep_test=cfg['indep_test'], use_tiers=tiers,
                                  max_k=resolved['max_k'], seed=cfg['seed'])
            started = time.perf_counter()
            result = discover(ds.X, ds.observed, z, resolved['latent_names'], mode='augmented', config=pc_cfg)
            duration = time.perf_counter() - started
            kinds = {**dict.fromkeys(ds.observed, 'observed'), **dict.fromkeys(resolved['latent_names'], 'latent')}
            write_graph(result.graph, staging, kinds)
            save_json(staging / 'meta.json', dict(status='ok', run_id=rid, config=cfg, dataset=src['dataset'],
                      resolved=resolved, diagnostics=src.get('diagnostics', {}), pc_info=result.graph.info,
                      timing={'pc_s': duration, 'original_fit_s': src.get('timing', {}).get('train_s')},
                      pack=dict(latent_file_sha256=fit_hash, latent_file=f'../{fit.name}/latents.npz')))

        return self.record(produce(self.out, self.cohort, ds, rid, cfg, False, None, calculate,
                                   self.scores, fit_id=fit.name))


def run_stage(stage, repo, out, block):
    if stage == 'b03-sweep' and block not in range(len(BLOCKS)):
        raise ValueError(f'b03-sweep requiert --block entre 0 et {len(BLOCKS) - 1} (ou un tableau Slurm).')
    if stage != 'b03-sweep' and block is not None:
        raise ValueError('--block est réservé à b03-sweep.')
    scores, versions = core_environment(repo, out)
    import numpy as np
    from cei_ivae.failure_modes import GridSpec, collect_specs
    from cei_ivae.failure_modes.datasets import load_dataset
    from cei_ivae.failure_modes.runner import plan_dataset
    cohort = STAGES[stage]
    parent, dataset_input, fit_grid, shape, count = STUDIES[cohort]
    parent = repo / parent
    table_input, grid_path = parent / dataset_input, parent / fit_grid
    specs = collect_specs([str(table_input)], {})
    if len(specs) != count:
        raise ValueError(f'{cohort}: {len(specs)} datasets, {count} requis.')
    grid = GridSpec.from_yaml(grid_path)
    if not grid.save_latents or grid.ivae != ['cpu_pilot'] or grid.indep_test != ['fisherz']:
        raise ValueError(f'Unexpected protocol: {grid_path}')
    completed = []
    for spec in specs:
        ds = load_dataset(spec)
        expected_u = {'B03': ['cell_type'], 'P02_pooled': ['regime']}.get(cohort, [])
        if cohort == 'B03':
            expected_names = [f'gene_{i}' for i in range(100)]
        elif cohort == 'G03':
            expected_names = [f'x{i}' for i in range(10)]
        else:
            expected_names = json_data(parent / 'data' / 'validation.json')['observed']
        if (ds.X.shape != shape or ds.aux_candidates != expected_u or ds.observed != expected_names
                or not np.isfinite(ds.X).all() or (ds.X.std(axis=0) == 0).any()
                or ds.spec.preprocessing != [{'name': 'standardize'}]):
            raise ValueError(f'Dimensions, rôles, données ou prétraitement inattendus: {ds.dataset_id}')
        capture_inputs(out, cohort, ds, grid_path)
        study = Study(cohort, repo, out, ds, grid, scores, versions)
        if stage == 'b03-pilot':
            fit = study.fit('all', 2, 0)
            study.replay_pc(fit, 0.001, True)
            study.replay_pc(fit, 0.01, False)
            study.fit('permuted', 2, 0)
        elif stage == 'b03-sweep':
            if block == 0:
                for alpha in ALPHAS:
                    study.observed(alpha)
            fit = study.fit(*BLOCKS[block])
            for alpha, tiers in itertools.product(ALPHAS, (True, False)):
                study.replay_pc(fit, alpha, tiers)
        else:
            study.observed()
            for rs, _ in plan_dataset(ds, grid):
                study.fit(rs.aux, int(rs.latent_dim.split(':')[1]), rs.seed)
        completed.extend(study.completed)
    tag = stage if block is None else f'{stage}-{block:02d}'
    save_json(out / 'receipts' / f'{tag}.json', dict(stage=stage, block=block, runs=sorted(set(completed))))
    print(f'{tag}: {len(set(completed))} dossiers complets. {out / "receipts" / (tag + ".json")}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True, help='Checkout experiments/paul')
    parser.add_argument('--out', type=Path, required=True, help='Output root for the initial study')
    parser.add_argument('stage', choices=['audit', *STAGES])
    parser.add_argument('--block', type=int, default=None, help='B03 sweep block 0–26')
    args = parser.parse_args()
    repo, out = args.repo.resolve(), args.out.resolve()
    require_repo(repo)
    if args.stage == 'audit':
        audit(repo, out)
    else:
        run_stage(args.stage, repo, out, args.block)


if __name__ == '__main__':
    main()
