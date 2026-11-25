"""Commandes du kit Microbio pour le nœud de connexion de Ruche."""
import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


PACK = Path(__file__).resolve().parent
INITIAL = PACK / 'initial' / 'run_initial.py'
PROPAGATION = PACK / 'propagation' / 'run.py'
MATH = {'math-pilot': 'pilot', 'math-sweep': 'sweep', 'math-learned': 'learned'}
# Chaque ligne donne le plafond mural, la RAM réservée, les CPU par tâche.
RESOURCES = {
    'b03-baseline': ('03:00:00', '8G', 2), 'math-pilot': ('00:15:00', '3G', 1),
    'b03-pilot': ('03:00:00', '8G', 2), 'g03-baseline': ('03:00:00', '8G', 2),
    'p02-baseline': ('02:00:00', '8G', 2), 'p02-pooled': ('04:00:00', '8G', 2),
    'b03-sweep': ('08:00:00', '8G', 2), 'math-sweep': ('02:00:00', '3G', 1),
    'math-learned': ('02:00:00', '6G', 1),
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def public_inputs(study):
    return [item for item in read_json(PACK / 'donnees' / 'inventaire.json')
            if study == 'all' or item['study'] == study]


def matches_input(path, item):
    raw = path.read_bytes()
    return (hashlib.sha256(raw).hexdigest() == item['sha256'] or
            hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest() == item['sha256_lf'])


def check_repo(repo):
    if not (repo / 'src/cei_ivae').is_dir():
        raise ValueError(f'Dépôt de Paul introuvable dans {repo}. Depuis le checkout des expériences, relancer la commande ou définir MICROBIO_REPO.')


def prepare(repo, study):
    check_repo(repo)
    plan = []
    existing = 0
    for item in public_inputs(study):
        rel = item['path']
        dest = repo / rel
        if not (repo / f"{item['study']}_ruche" / 'configs').is_dir():
            raise ValueError(f'Configs {item["study"]} absentes dans {repo}. Voir le guide, section « Autre checkout ».')
        if dest.is_file() and matches_input(dest, item):
            existing += 1
            continue
        if dest.exists() or dest.is_symlink():
            raise ValueError(f'Le fichier existant {dest} diffère de la matrice du lot de Paul. Conserver les deux versions dans deux checkouts distincts. Voir le guide.')
        src = PACK / 'donnees' / rel
        if not matches_input(src, item):
            raise ValueError(f'Empreinte du ZIP invalide pour {rel}. Extraire à nouveau le ZIP dans un dossier neuf.')
        plan.append((src, dest, item))
    for src, dest, item in plan:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, prefix='.microbio-', delete=False) as temp:
            tmp = Path(temp.name)
        try:
            shutil.copyfile(src, tmp)
            try:
                if os.name == 'nt':
                    tmp.rename(dest)  # Windows refuse une destination existante.
                else:
                    os.link(tmp, dest)  # publication atomique sans remplacement sur GPFS
            except FileExistsError:
                if not matches_input(dest, item):
                    raise ValueError(f'Conflit lors de la préparation de {dest}.')
        finally:
            tmp.unlink(missing_ok=True)
    print(f'{existing} matrice(s) déjà conforme(s), {len(plan)} restaurée(s).')


def audit(repo, out):
    check_repo(repo)
    subprocess.run([sys.executable, str(INITIAL), '--repo', str(repo), '--out', str(out / 'initial'), 'audit'], check=True)


def verify(repo, out):
    check_repo(repo)
    expected = read_json(PACK / 'sources.json')
    missing, changed = [], []
    for name, digest in expected['paul_files_sha256_lf'].items():
        f = repo / name
        if not f.is_file():
            missing.append(name)
        elif hashlib.sha256(f.read_bytes().replace(b'\r\n', b'\n')).hexdigest() != digest:
            changed.append(name)
    inconsistent = [d['path'] for d in public_inputs('all') if not (repo / d['path']).is_file() or not matches_input(repo / d['path'], d)]
    print(f'Dépôt {repo}\nRésultats {out}\nPython {sys.executable}\n', flush=True)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               PYTHONPATH=str(repo / 'src') + os.pathsep + os.environ.get('PYTHONPATH', ''))
    completed = subprocess.run([sys.executable, str(PACK / 'prevol.py'), str(repo), str(out)], env=env, check=False)
    report = {'expected_commits': {k: v for k, v in expected.items() if k.endswith('_commit')},
              'repo': str(repo), 'missing_source_files': missing, 'changed_source_files': changed,
              'missing_or_changed_data': inconsistent, 'python_check': completed.returncode}
    git = shutil.which('git')
    if git:
        rev = subprocess.run([git, '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True, text=True)
        if rev.returncode == 0:
            report['cluster_commit'] = rev.stdout.strip()
    sbatch = shutil.which('sbatch')
    report['sbatch'] = sbatch
    out.mkdir(parents=True, exist_ok=True)
    (out / 'prevol.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    if changed or missing:
        print(f'{len(changed)} source(s) modifiée(s), {len(missing)} manquante(s) par rapport aux fichiers de Paul. Liste dans {out / "prevol.json"}.')
    if inconsistent:
        print(f'{len(inconsistent)} entrée(s) absente(s) ou différente(s). Voir preparer et prevol.json.')
    if not sbatch:
        print('sbatch introuvable. Le lancement des jobs se fait sur le nœud de connexion de Ruche.')
    if completed.returncode or missing or inconsistent or not sbatch:
        raise ValueError('Prévol incomplet. Voir les messages ci-dessus. Une étude indépendante peut être lancée si ses fichiers et ses dépendances sont prêts.')
    print('Prévol réussi. Première reconstruction : lancer b03-baseline.')


def array_bounds(stage):
    if stage in MATH:
        result = subprocess.check_output([sys.executable, str(PROPAGATION), 'count', '--stage', MATH[stage]], text=True)
        return int(result.strip())
    return 27 if stage == 'b03-sweep' else 1


def array_expr(count, subset, concurrent):
    if count == 1:
        if subset is not None or concurrent is not None:
            raise ValueError('Cette étape est un job simple. Les options --taches et --simultanes servent aux tableaux Slurm.')
        return None
    target = subset or f'0-{count - 1}'
    if not re.fullmatch(r'\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*', target):
        raise ValueError('Format de --taches attendu : 0 ou 0-3 ou 0,2,4-6.')
    for piece in target.split(','):
        bounds = [int(v) for v in piece.split('-')]
        if not 0 <= bounds[0] <= bounds[-1] < count:
            raise ValueError(f'Indices valides pour cette étape : 0 à {count - 1}.')
    throttle = min(4, count) if concurrent is None else concurrent
    if throttle < 1:
        raise ValueError('--simultanes doit être positif.')
    return f'{target}%{throttle}'


def submit(args, repo, out):
    stage = args.stage
    mathematical = stage in MATH
    if not mathematical:
        check_repo(repo)
    duration, memory, cores = RESOURCES[stage]
    arr = array_expr(array_bounds(stage), args.taches, args.simultanes)
    logfile = f'{stage}-%A_%a.log' if arr else f'{stage}-%j.log'
    cmd = ['sbatch', '--parsable', '--nodes=1', '--ntasks=1', f'--cpus-per-task={cores}',
           f'--mem={memory}', f'--time={args.temps or duration}', f'--partition={args.partition}',
           f'--job-name={stage}', f'--chdir={PACK if mathematical else repo}', f'--output={out / "logs" / logfile}']
    if args.compte:
        cmd.append(f'--account={args.compte}')
    if not args.detacher:
        cmd.append('--wait')
    if arr:
        cmd.append('--array=' + arr)
    if mathematical:
        cmd += [str(PACK / 'math.slurm'), str(PROPAGATION), MATH[stage], str(out / 'propagation')]
    else:
        cmd += [str(PACK / 'initial' / 'job.slurm'), str(INITIAL), str(repo), str(out / 'initial'), stage]
    print(shlex.join(cmd), flush=True)
    if args.simuler:
        return
    if not shutil.which('sbatch'):
        raise ValueError('sbatch introuvable. Utiliser cette commande sur Ruche.')
    (out / 'logs').mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MICROBIO_PYTHON=sys.executable, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    # Slurm envoie l'identifiant immédiatement, même avec --wait. Le conserver avant le calcul.
    with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            line = line.rstrip()
            print(line, flush=True)
            jid = line.split(';', 1)[0]
            if jid.isdigit():
                receipt = {'id': jid, 'stage': stage, 'array': arr, 'utc': datetime.now(timezone.utc).isoformat(), 'command': cmd}
                (out / 'logs' / f'{stage}-{jid}-submission.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
        code = proc.wait()
    if code:
        raise ValueError(f'La soumission ou au moins une tâche a échoué (code {code}). Examiner {out / "logs"} et sacct, puis relancer le bloc concerné.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(os.environ.get('MICROBIO_REPO', '.')), help='checkout historique de Paul (défaut : dossier courant)')
    parser.add_argument('--out', type=Path, default=os.environ.get('MICROBIO_RUNS'), help='sorties persistantes (défaut : dossier frère du checkout)')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('audit', help='inventorier les sorties déjà disponibles')
    p = sub.add_parser('preparer', help='vérifier les matrices et remettre les CSV publics absents')
    p.add_argument('--etude', choices=['all', 'B03', 'G03', 'P02'], default='all')
    sub.add_parser('verifier', help='vérifier les données, dépendances, Slurm et le sens des arêtes')
    p = sub.add_parser('lancer', help='soumettre une étape Slurm avec attente par défaut')
    p.add_argument('stage', choices=list(RESOURCES))
    p.add_argument('--simuler', action='store_true', help='afficher exactement la commande sbatch')
    p.add_argument('--detacher', action='store_true', help='rendre la main dès la soumission')
    p.add_argument('--taches', help='indices base 0, p. ex. 0-3 ou 2,5')
    p.add_argument('--simultanes', type=int, help='tâches simultanées du tableau')
    p.add_argument('--temps', help='plafond Slurm, ex. 04:00:00')
    p.add_argument('--partition', default=os.environ.get('MICROBIO_PARTITION', 'cpu_med'))
    p.add_argument('--compte', default=os.environ.get('MICROBIO_ACCOUNT'))
    x = sub.add_parser('partager', help='préparer un ZIP compact des premières sorties brutes')
    x.add_argument('--volet', choices=['disponibles', 'b03', 'math'], default='disponibles')
    args = parser.parse_args()
    repo = args.repo.expanduser().resolve()
    out = (args.out or (repo.parent / 'resultats_microbio_20261123')).expanduser().resolve()
    if args.command == 'preparer':
        prepare(repo, args.etude)
    elif args.command == 'audit':
        audit(repo, out)
    elif args.command == 'verifier':
        verify(repo, out)
    elif args.command == 'lancer':
        submit(args, repo, out)
    else:
        from retour import make_return
        if args.volet != 'math' and (out / 'initial/receipts').is_dir():
            audit(repo, out)
        print(make_return(out, args.volet))


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
