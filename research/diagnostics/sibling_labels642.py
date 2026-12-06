"""Compare searched sibling-move labels at two budgets on the 642 development audit."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import statistics
import sys
import time

from move_ranking import INITIAL, TEACHER_SEARCH, Player, ab_player, after, eval_server, mover_points, static
from common import manifest, save, sha

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT/'research/results/move-ranking642'
NET = ROOT/'research/results/material-prior642/candidate.nnue'


def measure(job):
    checkpoint, out, cpu, seeds = job
    os.sched_setaffinity(0, [cpu])
    scratch = out/'work'/f'cpu{cpu}'
    scratch.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((AUDIT/'config.json').read_text())
    with ExitStack() as stack:
        port = stack.enter_context(eval_server(checkpoint, scratch))
        teacher = stack.enter_context(closing(Player('./chushogi-az', '', port=port)))
        ref = stack.enter_context(closing(Player('./chushogi-gen', '')))
        ref.cmd('rules lishogi', 'ok')
        candidate = ab_player(stack, str(NET))
        for seed in seeds:
            path = out/f'{seed}.json'
            if path.exists():
                continue
            rows = []
            for root in json.loads((AUDIT/f'{seed}.json').read_text()):
                if len(root['grades']) != 2:
                    continue
                moves = cfg['trajectories'][seed][:root['ply']]
                position = 'position sfen ' + INITIAL + ' moves ' + ' '.join(moves)
                ref.cmd(position, 'ok')
                if ref.cmd('sfen', 'sfen') != root['sfen']:
                    raise ValueError('archived history differs from root')
                children = []
                for move, old in sorted(root['grades'].items()):
                    if old['terminal'] or old['immediate_loss']:
                        raise ValueError('this audit expects two ongoing, referee-checked children')
                    child, status = after(ref, root['sfen'], move)
                    if status != 'playing':
                        raise ValueError('unexpected board ending')
                    row = dict(move=move, candidate_cp=-static(candidate, child))
                    for budget in (64,256):
                        teacher.cmd('seed 642', 'ok')
                        teacher.cmd(position + ' ' + move, 'ok')
                        command = TEACHER_SEARCH.replace('--sims 64', f'--sims {budget}')
                        start = time.monotonic()
                        a = json.loads(teacher.cmd(command, 'analysis'))
                        points = mover_points(a['root_score'])
                        # Version one of the development audit halved nonterminal scores.
                        reference = old['points'] if 'points_scale' in cfg else 2*old['points']
                        if budget == 64 and abs(points-reference) > 1e-6:
                            raise ValueError(f'64-simulation label differs at {seed}/{move}')
                        row[str(budget)] = dict(points=points, visits=a['visits'],
                                                seconds=time.monotonic()-start)
                    children.append(row)
                rows.append(dict(ply=root['ply'], phase=root['phase'], children=children))
            save(path, rows)


def sign(x):
    return (x > 0) - (x < 0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    checkpoint, out = args.checkpoint.resolve(), args.output.resolve()
    os.chdir(ROOT)
    cfg = json.loads((AUDIT/'config.json').read_text())
    seeds = sorted(cfg['trajectories'])
    cpus = sorted(os.sched_getaffinity(0))[:min(4,len(seeds))]
    if sha(checkpoint) != cfg['teacher']:
        raise ValueError('expected the original iteration 642 teacher')
    for name in ('chushogi-az','chushogi-ab','chushogi-gen','az/eval_server.py','az/model.py'):
        if sha(name) != cfg['files'][name]:
            raise ValueError(f'{name} differs from the original audit')
    manifest(out, dict(teacher=sha(checkpoint), candidate=sha(NET), audit=sha(AUDIT/'config.json'),
                       archived_rows={s:sha(AUDIT/f'{s}.json') for s in seeds},
                       source=sha(__file__), original_search=TEACHER_SEARCH, budgets=[64,256],
                       perspective='expected points for the root mover = 1 - child_score',
                       scoring_helper=sha(Path(__file__).with_name('move_ranking.py')), rules='lishogi',
                       repeat=4, cap=1000, seed=642, cpus=cpus, device='cpu', batch=1))
    with ProcessPoolExecutor(max_workers=len(cpus)) as pool:
        list(pool.map(measure, [(str(checkpoint),out,c,seeds[i::len(cpus)]) for i,c in enumerate(cpus)]))
    rows = [r for s in seeds for r in json.loads((out/f'{s}.json').read_text())]
    gaps = {b:[r['children'][0][b]['points']-r['children'][1][b]['points'] for r in rows]
            for b in ('64','256')}
    changes = Counter()
    for low,high in zip(gaps['64'],gaps['256']):
        if not low or not high:
            changes['tied_at_either_budget'] += 1
        elif sign(low) == sign(high):
            changes['same_preference'] += 1
        else:
            changes['reversed_preference'] += 1
    summary = dict(roots=len(rows), games_with_pairs=sum(bool(json.loads((out/f'{s}.json').read_text())) for s in seeds),
                   changes=dict(changes))
    for b,values in gaps.items():
        times = [child[b]['seconds'] for r in rows for child in r['children']]
        summary[b] = dict(median_absolute_gap_pp=100*statistics.median(map(abs,values)),
                          within_one_pp=sum(abs(x)<=.01 for x in values),
                          seconds_per_child=statistics.mean(times))
    save(out/'summary.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
