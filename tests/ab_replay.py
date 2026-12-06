"""Replay an archived match through the stock referee, checking the first terminal ply."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'az'))
from eval_match import INITIAL, PLY_CAP, Player


def replay(record, referee):
    referee.cmd(f'position sfen {INITIAL}', 'ok')
    counts = Counter([' '.join(INITIAL.split()[:3])])
    outcome, winner = 'playing', None
    for ply, move in enumerate(record['moves'], 1):
        assert outcome == 'playing', ('move after termination', ply, record['pair'])
        referee.cmd('move ' + move, 'ok')
        status = referee.cmd('status', 'status').split()
        key = ' '.join(referee.cmd('sfen', 'sfen').split()[:3])
        counts[key] += 1
        outcome = status[0]
        if len(status) == 2:
            winner = {'sente':0, 'gote':1}[status[1]]
        if outcome == 'playing' and counts[key] == 4:
            outcome = 'repetition'
        if outcome == 'playing' and ply >= PLY_CAP:
            outcome = 'moveLimit'
    if outcome == 'playing' and record['reason'] in ('time','resign'):
        outcome = record['reason']
        winner = 1 - len(record['moves']) % 2
    score = .5 if winner is None else int(winner == record['side_a'])
    assert (outcome,score) == (record['reason'],record['score']), record['pair']


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: python3 tests/ab_replay.py research/results/matches.json.gz')
    ref = Player('./chushogi-gen','')
    try:
        with gzip.open(sys.argv[1], 'rt') as f:
            runs = json.load(f)
        total = 0
        for name, run in runs.items():
            games = run['games']
            assert len(games)==2*run['config']['pairs']
            for a,b in zip(games[::2],games[1::2]):
                n = a['opening']
                assert n==b['opening'] and a['moves'][:n]==b['moves'][:n]
                assert (a['side_a'],b['side_a'])==(0,1)
                replay(a,ref)
                replay(b,ref)
            total += len(games)
            score = sum(g['score'] for g in games)/len(games)
            assert score == run['summary']['score']
        print(f'{total} games verified in {len(runs)} matched experiments')
    finally:
        ref.close()
