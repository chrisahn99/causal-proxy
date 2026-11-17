"""Evaluate observed-node skeleton and directed edges separately."""
import csv
import json
from pathlib import Path

def scores(pred, truth):
    tp = len(pred & truth)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(truth) if truth else 0.0
    return dict(tp=tp, fp=len(pred-truth), fn=len(truth-pred),
                precision=precision, recall=recall,
                f1=2*precision*recall/(precision+recall) if precision+recall else 0.0)

base = Path(__file__).resolve().parent
count = 0
summary = []
for file in sorted((base / 'results').glob('graphs/*/*/graph.json')):
    meta = json.loads(file.with_name('meta.json').read_text())
    if meta.get('status') != 'ok':
        continue
    with (base / 'data/P02_truth.csv').open() as f:
        truth = {(r['source'], r['target']) for r in csv.DictReader(f)}
    skeleton_truth = {frozenset(e) for e in truth}
    g = json.loads(file.read_text())
    observed = {n['name'] for n in g['nodes'] if n['kind'] == 'observed'}
    expected = set(json.loads((base / 'data/validation.json').read_text())['observed'])
    if observed != expected:
        raise ValueError('Expected the 20 nonconstant reference variables')
    edges = [e for e in g['edges'] if e['source'] in observed and e['target'] in observed]
    sk = {frozenset((e['source'],e['target'])) for e in edges}
    directed = {(e['source'],e['target']) for e in edges if e['type'] == '->'}
    report = dict(run=str(file.parent), skeleton=scores(sk,skeleton_truth),
                  directed=scores(directed,truth),
                  undirected_edges=sum(e['type'] == '--' for e in edges),
                  note='Undirected edges count for skeleton only. Directed recall counts unresolved orientations as misses; not a CPDAG equivalence score.')
    file.with_name('evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    summary.append(dict(dataset_id=file.parent.parent.name, run_id=file.parent.name,
        skeleton_precision=report['skeleton']['precision'], skeleton_recall=report['skeleton']['recall'],
        skeleton_f1=report['skeleton']['f1'], directed_f1=report['directed']['f1'],
        undirected_edges=report['undirected_edges']))
    count += 1
if not count:
    raise SystemExit('No successful graph found')
with (base / 'results/summary.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(summary)
