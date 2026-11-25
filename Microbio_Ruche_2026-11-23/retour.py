"""Archive de travail pour relire ensemble les résultats des deux pilotes."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


def make_return(out, volet):
    initial = out / 'initial'
    paths = set()
    selection = {'B03': [], 'math': []}

    def add(path):
        if path.is_file():
            paths.add(path)

    if volet != 'math':
        for name in ('b03-baseline', 'b03-pilot'):
            receipt = initial / 'receipts' / f'{name}.json'
            if not receipt.is_file():
                continue
            doc = json.loads(receipt.read_text(encoding='utf-8'))
            runs = doc['runs']
            if not isinstance(runs, list) or not runs:
                raise ValueError(f'Liste de graphes vide dans {receipt}.')
            add(receipt)
            for rel in runs:
                run = (initial / rel).resolve()
                if not run.is_relative_to((initial / 'corpus/B03/graphs').resolve()) or not (run / 'graph.json').is_file():
                    raise ValueError(f'Graphe B03 absent ou chemin inattendu : {rel}. Relancer {name}.')
                for file in run.iterdir():
                    add(file)
            selection['B03'].append({'step': name, 'runs': runs})
        if selection['B03']:
            for path in (initial / 'corpus/B03/datasets').glob('**/*'):
                add(path)
            for name in ('index.csv', 'audit.json'):
                add(initial / name)

    if volet != 'b03':
        for task in sorted((out / 'propagation/pilot').glob('task_*')):
            if not (task / 'complete.json').is_file():
                continue
            for name in ('graphs.jsonl', 'worlds.jsonl', 'representations.jsonl', 'ci.jsonl.gz', 'draws.npz', 'complete.json'):
                path = task / name
                if not path.is_file():
                    raise ValueError(f'Pilote incomplet : {path} manque.')
                add(path)
            selection['math'].append(task.name)
    if not any(selection.values()):
        raise ValueError('Aucun pilote terminé pour cette sélection. Lancer b03-baseline ou math-pilot, puis partager.')
    for name in ('prevol.json', 'environnement.json'):
        add(out / name)
    for prefix in ('b03-baseline', 'b03-pilot', 'math-pilot'):
        for path in (out / 'logs').glob(prefix + '-*-submission.json'):
            add(path)
    folder = out / 'retours'
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    dest = folder / f'premiers_resultats_{stamp}.zip'
    with NamedTemporaryFile(dir=folder, delete=False, suffix='.part') as f:
        tmp = Path(f.name)
    try:
        with ZipFile(tmp, 'w', compression=ZIP_DEFLATED, compresslevel=4) as z:
            for path in sorted(paths):
                z.write(path, path.relative_to(out).as_posix())
            z.writestr('selection.json', json.dumps(selection, ensure_ascii=False, indent=2) + '\n')
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest
