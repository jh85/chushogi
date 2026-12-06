"""Compare two exported signed NNUE students with their teacher on fresh whole games."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import save, sha
from train import features


def games(cfg):
    return range(cfg['seed'], cfg['seed'] + cfg['games'])


def evaluate(model, sfens):
    cmds = ['setoption name EvalFile value ' + str(model)]
    for sfen in sfens:
        cmds.extend(('position sfen ' + sfen, 'eval'))
    run = subprocess.run(['./chushogi-ab'], input='\n'.join([*cmds, 'quit', '']),
                         text=True, check=True, capture_output=True)
    answers = run.stdout.splitlines()
    if len(answers) != len(sfens) or any(not row.startswith('eval ') for row in answers):
        raise ValueError('incomplete engine evaluation: ' + run.stdout[:200])
    return np.array([int(row.split()[1]) for row in answers])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('train', type=Path)
    p.add_argument('test', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('students', nargs=2, type=Path, help='16-unit control, then 64-unit candidate')
    args = p.parse_args()
    train, test = [json.loads((d / 'config.json').read_text()) for d in (args.train, args.test)]
    for key in ('checkpoint', 'target_kind', 'cp_scale', 'rules', 'repeat', 'cap'):
        if train[key] != test[key]:
            raise ValueError(f'mismatched test label provenance: {key}')
    if set(games(train)) & set(games(test)):
        raise ValueError('train and test game seeds overlap')
    seen = set()
    for seed in games(train):
        for row in (args.train / f'{seed}.tsv').read_text().splitlines():
            seen.add(tuple(features(row.split('\t')[0])))
    sfens, targets, game_ids = [], [], []
    skips = Counter()
    test_seen = set()
    for seed in games(test):
        rows = (args.test / f'{seed}.tsv').read_text().splitlines()
        probs = json.loads((args.test / 'wdl' / f'{seed}.json').read_text())['probabilities']
        for row, (win, draw, loss) in zip(rows, probs, strict=True):
            sfen, _, target = row.split('\t')
            if abs(win + draw + loss - 1) > 1e-5 or round(test['cp_scale'] * (win-loss)) != int(target):
                raise ValueError(f'inconsistent teacher target in game {seed}')
            key = tuple(features(sfen))
            if key in seen or key in test_seen:
                skips['in_training_corpus' if key in seen else 'duplicate_in_test'] += 1
                continue
            test_seen.add(key)
            sfens.append(sfen)
            targets.append(win + .5 * draw)
            game_ids.append(seed)
    targets = np.array(targets)
    game_ids = np.array(game_ids)
    report = dict(checkpoint=test['checkpoint'], source_games=test['source_games_sha256'],
                  training_games=train['source_games_sha256'], test_manifest=sha(args.test / 'config.json'),
                  train_manifest=sha(args.train / 'config.json'), cpu_engine=sha('chushogi-ab'),
                  script=sha(__file__), retained=len(targets), skipped=dict(skips),
                  games=len(np.unique(game_ids)), cp_scale=test['cp_scale'],
                  neutral_mae=float(np.abs(.5 - targets).mean()), models=[])
    errors = []
    for model in args.students:
        pred = .5 + evaluate(model, sfens) / (2 * test['cp_scale'])
        errors.append(abs(pred-targets))
        report['models'].append(dict(path=str(model), sha256=sha(model), bytes=model.stat().st_size,
                                     mae=float(errors[-1].mean()),
                                     outside_unit_interval=int(((pred < 0) | (pred > 1)).sum())))
    # Resample independent games, retaining all positions within each sampled game.
    totals = np.array([[np.sum((errors[1]-errors[0])[game_ids == seed]), np.sum(game_ids == seed)]
                       for seed in np.unique(game_ids)])
    rng = np.random.default_rng(37)
    boot = totals[rng.integers(len(totals), size=(10000, len(totals)))].sum(axis=1)
    report['candidate_minus_control_mae'] = float((errors[1]-errors[0]).mean())
    report['game_bootstrap_95'] = np.quantile(boot[:, 0] / boot[:, 1], [.025, .975]).tolist()
    save(args.out, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
