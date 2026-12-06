"""Mute only the fitted distance rows and re-score the held-out sibling pairs."""
from itertools import combinations
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
import lion_royal642 as trial
from common import save, sha


def child_scores(engine, model, rows):
    commands = ['setoption name EvalFile value ' + str(model)]
    for row in rows:
        for child in row['children']:
            commands.extend(['position sfen ' + child['sfen'], 'eval'])
    output = subprocess.run([engine], input='\n'.join([*commands, 'quit', '']), text=True,
                            capture_output=True, check=True).stdout.splitlines()
    if len(output) != 3 * len(rows) or any(not line.startswith('eval ') for line in output):
        raise ValueError('incomplete C++ evaluations')
    return -np.array([int(line.split()[1]) for line in output]).reshape(-1, 3)


def run():
    load = trial.task.pilot.load
    cfg, summary = [load(trial.OUT / name) for name in ('config.json', 'summary.json')]
    engine = trial.BUILD / 'chushogi-ab'
    archive = trial.task.OUT / 'labels.json.gz'
    if sha(engine) != cfg['binaries']['chushogi-ab'] or sha(archive) != cfg['archive']:
        raise ValueError('unexpected search build or labels')
    all_rows = [r for r in trial.task.read_archive(archive) if r['split'] == 'train']
    arms = ['control', 'muted', 'distance']
    groups = ['different', 'same']
    credits = np.zeros((2, len(trial.screen.SEEDS), 3))
    counts = np.zeros(2, dtype=int)
    with tempfile.TemporaryDirectory() as tmp:
        muted = Path(tmp) / 'muted.nnue'
        for fold in range(3):
            rows = [r for r in all_rows if cfg['folds'][str(r['seed'])] == fold]
            pairs = []
            for i, row in enumerate(rows):
                signatures = []
                for c in row['children']:
                    distances = trial.distances(c['sfen'])
                    signatures.append(tuple(distances.count(d) - distances.count(-d)
                                            for d in range(1, trial.DISTANCES + 1)))
                for a, b in combinations(range(3), 2):
                    ca, cb = [row['children'][j] for j in (a, b)]
                    if not (trial.fit.ordinary(ca) and trial.fit.ordinary(cb)):
                        continue
                    low, high = (ca['labels'][k]['points'] - cb['labels'][k]['points']
                                 for k in ('64', '256'))
                    if abs(low) >= .01 and high != 0:
                        group = int(signatures[a] == signatures[b])
                        pairs.append((i, a, b, high, group))
                        counts[group] += 1
            for j, seed in enumerate(trial.screen.SEEDS):
                paths = {}
                for arm in ['control', 'distance']:
                    name = f'{arm}-{fold}-{seed}'
                    paths[arm] = trial.RUN / (name + '.nnue')
                    if sha(paths[arm]) != summary['hashes'][name]:
                        raise ValueError('changed fold model')
                payload = bytearray(paths['distance'].read_bytes())
                if not payload.startswith(trial.HEADER):
                    raise ValueError('unexpected feature layout')
                lo = len(trial.HEADER) + trial.BASE * 16 * 2
                hi = lo + trial.DISTANCES * 16 * 2
                if hi + 32 != len(payload):
                    raise ValueError('unexpected model size')
                payload[lo:hi] = bytes(hi - lo)
                muted.write_bytes(payload)
                paths['muted'] = muted
                scores = np.stack([child_scores(engine, paths[arm], rows) for arm in arms], axis=-1)
                for i, a, b, high, group in pairs:
                    credits[group, j] += (1 + np.sign(high * (scores[i, a] - scores[i, b]))) / 2
    expected = summary['coverage']['cross_validation']
    if counts[0] != expected['pairs_with_different_vectors'] or counts.sum() != expected['eligible_pairs']:
        raise ValueError('unexpected stratum sizes')
    pooled = credits.sum(axis=0) / counts.sum()
    for arm in ['control', 'distance']:
        np.testing.assert_array_equal(pooled[:, arms.index(arm)],
                                      summary['cross_validation'][arm]['agreement_by_seed'])
    results = {}
    for i, group in enumerate(groups):
        rates = credits[i].mean(axis=0) / counts[i]
        results[group] = dict(pairs=int(counts[i]), **dict(zip(arms, rates.tolist())))
    results['all'] = dict(pairs=int(counts.sum()), **dict(zip(arms, pooled.mean(axis=0).tolist())))
    save(trial.OUT / 'muted-rows.json', dict(driver=sha(__file__), experiment=sha(trial.OUT/'summary.json'),
         cohorts='Exploratory stratification by signed distance vector equality in held-out siblings',
         scores=results))
    print(results)


if __name__ == '__main__':
    run()
