"""Compare two levels of handcrafted supervision with a fixed NNUE and common validation labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import manifest, save, sha


def labels(rows, depth):
    run = subprocess.run(
        ['./ab-lab', 'bench', str(depth), str(depth), '0'],
        input=''.join(sfen + '\n' for sfen, _, _ in rows),
        text=True, capture_output=True, check=True)
    return [int(line.split()[1]) for line in run.stdout.splitlines()]


def audit(network, groups):
    commands = ['setoption name EvalFile value ' + str(network)]
    targets = []
    for group in groups:
        for row in group:
            commands.extend(['position sfen ' + row['sfen'], 'eval'])
            targets.append(row['deeper'])
    run = subprocess.run(['./chushogi-ab'], input='\n'.join([*commands, 'quit', '']),
                         capture_output=True, text=True, check=True)
    scores = [int(line.split()[1]) for line in run.stdout.splitlines() if line.startswith('eval ')]
    errors = [abs(s-t)/100 for s,t in zip(scores, targets, strict=True)]
    return statistics.mean(errors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('audit', type=Path, help='output directory of research/diagnostics/labels.py')
    p.add_argument('out', type=Path)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    cfg = json.loads((a.data/'config.json').read_text())
    seeds = list(range(cfg['seed'], cfg['seed'] + cfg['games']))
    # Use exactly the same whole-game split as read_games() in train.py.
    shuffled = seeds.copy()
    np.random.default_rng(37).shuffle(shuffled)
    valid = set(shuffled[:max(1,len(shuffled)//5)])
    data_hash = hashlib.sha256()
    for seed in seeds:
        data_hash.update(bytes.fromhex(sha(a.data/f'{seed}.tsv')))
    phase_files = [a.audit/f'phase-{i}.json' for i in range(3)]
    design = dict(data_sha256=data_hash.hexdigest(), script=sha(__file__),
                  trainer=sha('research/train.py'), engine=sha('ab-lab'), player=sha('chushogi-ab'),
                  audit_sha256=[sha(f) for f in phase_files], training_seed=37, epochs=12,
                  validation='depth 2, QDepth 2 for both players', roots='SFEN, no prior history',
                  keep='finite at both depths, abs(score) < 25000')
    manifest(a.out, design)
    datasets = [a.out/f'data-d{d}' for d in (1,2)]
    for d, ds in enumerate(datasets, 1):
        manifest(ds, {**cfg, 'target':f'training depth {d} QDepth {d}', **design})

    def relabel(seed):
        paths = [ds/f'{seed}.tsv' for ds in datasets]
        if all(path.exists() for path in paths):
            return
        rows = [line.split('\t') for line in (a.data/f'{seed}.tsv').read_text().splitlines()]
        shallow, deep = labels(rows, 1), labels(rows, 2)
        kept = [(sfen, raw, s, d) for (sfen,raw,_),s,d in zip(rows, shallow, deep, strict=True)
                if max(abs(s), abs(d)) < 25000]
        for ds, path in enumerate(paths):
            tmp = path.with_suffix('.tmp')
            tmp.write_text(''.join(f'{sfen}\t{raw}\t{d if ds or seed in valid else s}\n'
                                   for sfen,raw,s,d in kept))
            tmp.replace(path)

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(relabel, seeds))
    groups = [[row for row in json.loads(f.read_text()) if abs(row['deeper']) < 25000]
              for f in phase_files]
    results = dict(design=design, games=cfg['games'], audit_positions=sum(map(len,groups)), fits={})
    for d, ds in enumerate(datasets, 1):
        out = a.out/f'net-d{d}'
        subprocess.run([sys.executable, 'research/train.py', str(ds), str(out),
                        '--seed', '37', '--epochs', '12'], check=True)
        fit = json.loads((out/'metrics.json').read_text())
        fit['audit_mae_pawns'] = audit(out/'best.nnue', groups)
        results['fits'][str(d)] = fit
    save(a.out/'comparison.json', results)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
