"""Vérification rapide sur le même interpréteur que les futurs jobs."""
import importlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import re
import sys


def main(repo, out):
    out.mkdir(parents=True, exist_ok=True)
    record = {'python': sys.version.split()[0], 'executable': sys.executable, 'versions': {}, 'errors': []}
    if not (3, 10) <= sys.version_info[:2] < (3, 13):
        record['errors'].append('Le projet de Paul déclare Python 3.10 à 3.12.')
    for module, pkg in [('numpy', 'numpy'), ('scipy', 'scipy'), ('pandas', 'pandas'),
                        ('sklearn', 'scikit-learn'), ('torch', 'torch'), ('yaml', 'PyYAML'),
                        ('networkx', 'networkx'), ('causallearn', 'causal-learn')]:
        try:
            importlib.import_module(module)
            record['versions'][pkg] = version(pkg)
        except (ImportError, OSError, PackageNotFoundError) as err:
            record['errors'].append(f'{pkg} : {err}')
    if not record['errors']:
        try:
            import numpy as np
            from cei_ivae.causal import pc
            if not Path(pc.__file__).resolve().is_relative_to((repo / 'src').resolve()):
                raise ValueError(f'Le module chargé vient de {pc.__file__}.')
            rng = np.random.default_rng(2311)
            raw = rng.normal(size=(512, 3))
            q, _ = np.linalg.qr(raw - raw.mean(axis=0))
            # Deux parents marginalement orthogonaux et un enfant qui dépend des deux.
            x = np.column_stack((q[:, 0], q.sum(axis=1), q[:, 1]))
            graph = pc.run_pc(x, ['parent_A', 'enfant', 'parent_C'], alpha=0.01)
            record['pc_collider'] = graph.adj.astype(int).tolist()
            if record['pc_collider'] != [[0, 1, 0], [0, 0, 0], [0, 1, 0]]:
                raise ValueError('Le collider du prévol a une adjacency inattendue. Vérifier la convention du graphe et causal-learn.')
            cache = getattr(graph.raw.test, 'pvalue_cache', {})
            record['ci_cache_entries'] = sum(bool(re.fullmatch(r'\d+;\d+(?:\|[\d.]+)?', str(k))) for k in cache)
            if not record['ci_cache_entries']:
                raise ValueError('Format du cache Fisher-Z incompatible avec l’enregistrement des tests du volet mathématique.')
            print('PC/Fisher-Z a retrouvé le collider de contrôle et les deux flèches attendues.')
        except Exception as err:
            record['errors'].append(str(err))
    (out / 'environnement.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for message in record['errors']:
        print(message, file=sys.stderr)
    return int(bool(record['errors']))


if __name__ == '__main__':
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
