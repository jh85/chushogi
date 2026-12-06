"""Compare the guarded match export and its teacher on the same validation move pairs."""
from collections import defaultdict
from contextlib import ExitStack, closing
import gzip
from itertools import combinations
import json
import math
import os
from pathlib import Path

import numpy as np

from move_ranking import INITIAL, Player, ab_player, search, static
from common import save, sha
from sibling_scale642 import MIN_GAP, ordinary

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'research/results'
MATCH = RESULTS / 'guard-vs-az642'
SNAPSHOT = ROOT / 'research/runs/guard-vs-az642/snapshot'
MODEL = 'new_control-1234200'
METRICS = ['nnue_static', 'nnue_depth2', 'nnue_depth3', 'az_value_head', 'az_64']


def read(path):
    if path.suffix == '.gz':
        with gzip.open(path, 'rt') as source:
            return json.load(source)
    return json.loads(path.read_text())


def main():
    os.chdir(SNAPSHOT)
    corpus = RESULTS / 'sibling-train642'
    fits = RESULTS / 'lion-encounters642'
    match = read(MATCH / 'config.json')
    fit = read(fits / 'results.json')
    labels, histories = corpus / 'labels.json.gz', corpus / 'trajectories.json.gz'
    assert sha(labels) == read(corpus / 'summary.json')['labels_sha256']
    assert sha('prior-signed.nnue') == match['files']['prior-signed.nnue'] == fit['models'][MODEL]
    assert all(sha(f) == match['files'][f] for f in ('chushogi-gen', 'chushogi-ab'))
    assert sha(fits / 'predictions.json.gz') == fit['predictions']
    archived = read(fits / 'predictions.json.gz')
    expected = dict(zip(zip(archived['seed'], archived['sfen']), archived['static'][MODEL], strict=True))
    games = read(histories)
    credits = defaultdict(list)
    contributing_roots = children = 0
    with ExitStack() as stack:
        ref = stack.enter_context(closing(Player('./chushogi-gen', '')))
        ref.cmd('rules lishogi', 'ok')
        engine = ab_player(stack, 'prior-signed.nnue')
        for option in match['options_a']:
            key, value = option.split('=')
            engine.send(f'setoption name {key} value {value}')
        engine.ready()
        for row in read(labels):
            if row['split'] != 'validation':
                continue
            alternatives = row['children']
            eligible = [i for i, child in enumerate(alternatives) if ordinary(child)]
            pairs = []
            for a, b in combinations(eligible, 2):
                low, high = (alternatives[a]['labels'][n]['points'] - alternatives[b]['labels'][n]['points']
                             for n in ('64', '256'))
                if abs(low) >= MIN_GAP and high != 0:
                    pairs.append((a, b, high))
            if not pairs:
                continue
            contributing_roots += 1
            seed = row['seed']
            moves = games[str(seed)]['moves'][:row['ply']]
            position = f'position sfen {INITIAL} moves ' + ' '.join(moves)
            ref.cmd(position, 'ok')
            assert ref.cmd('sfen', 'sfen') == row['sfen']
            scores = {}
            for i in sorted({child for a, b, _ in pairs for child in (a, b)}):
                child = alternatives[i]
                history = position + ' ' + child['move']
                ref.cmd(history, 'ok')
                assert ref.cmd('sfen', 'sfen') == child['sfen']
                cp = -static(engine, child['sfen'])
                assert cp == expected[seed, row['sfen']][i]
                values = [cp]
                for depth in (2, 3):
                    engine.send('usinewgame')
                    engine.send(history)
                    value, _ = search(engine, depth)
                    values.append(-value)
                low, high = (child['labels'][n] for n in ('64', '256'))
                head = low['search']['root_value']
                w, d, _ = high['search']['root_wdl']
                assert head == high['search']['root_value'] and math.isclose(head, w + 0.5*d, abs_tol=2e-6)
                scores[i] = np.array([*values, 1 - head, low['points']])
                children += 1
            for a, b, target in pairs:
                credits[seed].append((1 + np.sign((scores[a] - scores[b]) * target)) / 2)
    counts = np.array([len(v) for v in credits.values()])
    totals = np.stack([np.sum(v, axis=0) for v in credits.values()])
    rates = totals.sum(axis=0) / counts.sum()
    prior = fit['static']['broad']['ordering']
    assert counts.sum() == prior['count'] and rates[0] == prior['by_seed']['new_control'][0]
    rng_seed = 1494200
    draws = np.random.default_rng(rng_seed).integers(len(counts), size=(10000, len(counts)))
    sampled = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
    delta = sampled[:, 2] - sampled[:, 0]
    report = dict(games=len(counts), roots=contributing_roots, children=children, pairs=int(counts.sum()),
                  agreement=dict(zip(METRICS, rates.tolist())),
                  depth3_minus_static_game_bootstrap95=np.quantile(delta, [.025, .975]).tolist(),
                  bootstrap_seed=rng_seed, resamples=len(draws), options=match['options_a'], qdepth=match['qdepth'],
                  split='broad validation, ordinary both budgets, absolute 64 gap >= 0.01, untied at 256',
                  perspective='original mover, half credit for tied predictions', reference='256-simulation searched points',
                  labels=sha(labels), histories=sha(histories), model=sha('prior-signed.nnue'),
                  teacher=match['files']['teacher.pt'], engine=sha('chushogi-ab'), driver=sha(__file__))
    save(MATCH / 'teacher-agreement.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
