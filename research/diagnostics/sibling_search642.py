"""Compare the two frozen NNUE fits on searched sibling moves from the development pilot."""
from collections import defaultdict
from contextlib import ExitStack, closing
import gzip
from itertools import combinations
import json
import os
from pathlib import Path

import numpy as np

from move_ranking import INITIAL, Player, ab_player, search, static
from common import save, sha
from sibling_scale642 import MIN_GAP, PILOT, ordinary

ROOT = PILOT.parents[2]
RESULTS = PILOT.parent
ARMS = ('value', 'value-ranking')
SEED = 1204200


def main():
    os.chdir(ROOT)
    labels = PILOT/'labels.json.gz'
    histories = PILOT/'trajectories.json.gz'
    raw = json.loads(gzip.decompress(labels.read_bytes()))
    games = json.loads(gzip.decompress(histories.read_bytes()))
    with (RESULTS/'sibling-train642/training/summary.json').open() as f:
        exports = json.load(f)['models']
    baseline = json.loads((PILOT/'config.json').read_text())
    assert sha(labels) == json.loads((PILOT/'summary.json').read_text())['labels_sha256']
    for name in ('chushogi-ab','chushogi-gen'):
        assert sha(name) == baseline['files'][name]
    by_game = defaultdict(list)
    seen_roots = 0
    with ExitStack() as stack:
        ref = stack.enter_context(closing(Player('./chushogi-gen','')))
        ref.cmd('rules lishogi','ok')
        engines = {}
        for arm in ARMS:
            path = RESULTS/'sibling-train642/training'/(arm+'.nnue')
            assert sha(path) == exports[arm]['sha256']
            engines[arm] = ab_player(stack, str(path))
        for r in raw:
            cs = [c for c in r['children'] if ordinary(c)]
            pairs = []
            for a,b in combinations(cs,2):
                low, high = (a['labels'][k]['points'] - b['labels'][k]['points'] for k in ('64','256'))
                if abs(low) >= MIN_GAP and high != 0:
                    pairs.append((a['move'],b['move'],high))
            if not pairs:
                continue
            seen_roots += 1
            prefix = games[str(r['seed'])]['moves'][:r['ply']]
            position = 'position sfen '+INITIAL+' moves '+' '.join(prefix)
            ref.cmd(position,'ok')
            assert ref.cmd('sfen','sfen') == r['sfen']
            needed = {m for a,b,_ in pairs for m in (a,b)}
            scores = {}
            for c in cs:
                if c['move'] not in needed:
                    continue
                ref.cmd(position+' '+c['move'],'ok')
                assert ref.cmd('sfen','sfen') == c['sfen']
                values = []
                for engine in engines.values():
                    values.append(-static(engine,c['sfen']))
                    engine.send('position startpos moves '+' '.join([*prefix,c['move']]))
                    cp, _ = search(engine,2)
                    values.append(-cp)
                scores[c['move']] = np.array(values)
            for a,b,high in pairs:
                by_game[r['seed']].append((1+np.sign((scores[a]-scores[b])*high))/2)
    totals = np.array([np.sum(pairs,axis=0) for pairs in by_game.values()])
    counts = np.array([len(pairs) for pairs in by_game.values()])
    rates = totals.sum(axis=0)/counts.sum()
    draws = np.random.default_rng(SEED).integers(len(counts),size=(10000,len(counts)))
    resampled = totals[draws].sum(axis=1)/counts[draws].sum(axis=1)[:,None]
    deltas = {}
    for name, first, second in [('ranking_minus_value_static',2,0),('ranking_minus_value_searched',3,1),
                                ('searched_minus_static_ranking',3,2)]:
        deltas[name] = dict(estimate=float(rates[first]-rates[second]),
                            game_bootstrap95=np.quantile(resampled[:,first]-resampled[:,second],[.025,.975]).tolist())
    report = dict(roots=seen_roots, games=len(counts), pairs=int(counts.sum()),
                  agreement={arm:dict(static=float(rates[2*i]),two_child_plies=float(rates[2*i+1]))
                             for i,arm in enumerate(ARMS)}, differences=deltas,
                  bootstrap_seed=SEED, bootstrap_resamples=10000, qdepth=2, pvs=False,
                  filters='ordinary at both budgets, 64-simulation gap >= .01; score against 256, half credit for cp ties',
                  labels=sha(labels), trajectories=sha(histories), engine=sha('chushogi-ab'), driver=sha(__file__),
                  models={arm:exports[arm]['sha256'] for arm in ARMS})
    save(PILOT/'searched-fits.json', report)
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
