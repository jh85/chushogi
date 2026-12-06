"""Compare NNUE and material move choices on fresh, complete development trajectories."""
import argparse
from collections import Counter
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import statistics
import sys
import time

RESEARCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RESEARCH), str(RESEARCH / 'experiments')]
from common import manifest, revision, save, sha
from match import INITIAL, PLY_CAP, Player, USI, eval_server
from searched_trajectories import search

STUDENT = 'research/models/az642-signed16.nnue'
TEACHER_SEARCH = ('analyze az --sims 64 --batch 1 --repetition fourfold '
                  '--mate-nodes 5000 --probe-depth 3 --probe-nodes 2000 --proof-aware 1 --royal-filter 1')
PHASES = ('early', 'middle', 'late')


def ab_player(stack, model, advance=2):
    engine = stack.enter_context(closing(USI('./chushogi-ab')))
    for key, value in dict(EvalFile=model, QDepth=2, Advance=advance).items():
        engine.send(f'setoption name {key} value {value}')
    engine.ready()
    return engine


def static(engine, sfen):
    engine.send('position sfen ' + sfen)
    engine.send('eval')
    line, _ = engine.read('eval', time.monotonic() + 15)
    return int(line.split()[1])


def board_key(sfen):
    return sfen.rsplit(' ', 1)[0]


def terminal(status, side, repetition_count, ply):
    """Return points for the named side, or None while the game is live."""
    fields = status.split()
    if fields[0] != 'playing':
        return float(fields[1] == side) if len(fields) == 2 else 0.5
    if repetition_count >= 4 or ply >= PLY_CAP:
        return 0.5
    return None


def analyze(teacher, moves):
    teacher.cmd('seed 642', 'ok')
    teacher.cmd('position sfen ' + INITIAL + ' moves ' + ' '.join(moves), 'ok')
    return json.loads(teacher.cmd(TEACHER_SEARCH, 'analysis'))


def mover_points(child_score):
    """MCTS backs up P(win) + P(draw)/2 for the child side to move."""
    if not 0 <= child_score <= 1:
        raise ValueError(f'expected an AlphaZero score in [0, 1], got {child_score}')
    return 1 - child_score


def after(ref, sfen, move):
    ref.cmd('position sfen ' + sfen, 'ok')
    ref.cmd('move ' + move, 'ok')
    return ref.cmd('sfen', 'sfen'), ref.cmd('status', 'status')


def grade(ref, teacher, material, root_material, history, side, moves, candidate, child, outcome):
    if outcome is not None:
        return dict(points=outcome, terminal=True, immediate_loss=False, material_change=None)
    ref.cmd('position sfen ' + child, 'ok')
    replies = ref.cmd('legal', 'legal').split()
    result = analyze(teacher, [*moves, candidate])
    reply = result['best_move']
    if reply not in replies:
        raise ValueError(f'illegal teacher reply {reply}')
    # The child root score is expected points for the opponent. Inspect every legal reply
    # as well, since a finite MCTS budget can miss a terminal move.
    points = mover_points(result['root_score'])
    for move in replies:
        grandchild, status = after(ref, child, move)
        key = board_key(grandchild)
        count = history[key] + int(key == board_key(child)) + 1
        if terminal(status, side, count, len(moves)+2) == 0:
            return dict(points=0, terminal=False, immediate_loss=True, reply=move,
                        reason=status, material_change=None)
    grandchild, _ = after(ref, child, reply)
    # Two plies restore the original mover's evaluation perspective.
    return dict(points=points, raw_points=mover_points(result['root_value']), terminal=False,
                immediate_loss=False, reply=reply, visits=result['visits'],
                material_change=static(material, grandchild) - root_material)


def audit(ref, teacher, engines, material, moves, phase):
    ref.cmd('position sfen ' + INITIAL, 'ok')
    history = Counter([board_key(INITIAL)])
    for move in moves:
        ref.cmd('move ' + move, 'ok')
        root = ref.cmd('sfen', 'sfen')
        history[board_key(root)] += 1
    side = 'sente' if root.split()[1] == 'b' else 'gote'
    if terminal(ref.cmd('status', 'status'), side, history[board_key(root)], len(moves)) is not None:
        raise ValueError('sampled a terminal root')
    legal = sorted(ref.cmd('legal', 'legal').split())
    preferred = analyze(teacher, moves)['best_move']
    if preferred not in legal:
        raise ValueError(f'illegal teacher choice {preferred}')
    choices = {}
    for name, engine in engines.items():
        engine.send('position startpos moves ' + ' '.join(moves))
        _, choices[name] = search(engine, 3)
        if choices[name] not in legal:
            raise ValueError(f'illegal {name} choice {choices[name]}')
    children = {}
    ranks = {name: {} for name in engines}
    for move in legal:
        child, status = after(ref, root, move)
        outcome = terminal(status, side, history[board_key(child)] + 1, len(moves) + 1)
        children[move] = (child, outcome)
        for name, engine in engines.items():
            ranks[name][move] = -static(engine, child) if outcome is None else int((2*outcome-1)*30000)
    # Midranks give tied static scores equal credit.
    teacher_rank = {}
    for name, scores in ranks.items():
        value = scores[preferred]
        teacher_rank[name] = 1 + sum(s > value for s in scores.values()) + (sum(s == value for s in scores.values())-1)/2
    root_material = static(material, root)
    grades = {m: grade(ref, teacher, material, root_material, history, side, moves, m, *children[m])
              for m in sorted(set(choices.values()))}
    return dict(phase=phase, ply=len(moves), sfen=root, legal=len(legal), teacher_move=preferred,
                static_rank=teacher_rank, static_scores=ranks, choices=choices, grades=grades)


def metrics(rows):
    result = dict(positions=len(rows))
    for name in ('nnue', 'handcrafted'):
        grades = [r['grades'][r['choices'][name]] for r in rows]
        result[name] = dict(mean_teacher_points=statistics.mean(g['points'] for g in grades),
                            teacher_move_matches=sum(r['choices'][name] == r['teacher_move'] for r in rows),
                            median_static_rank=statistics.median(r['static_rank'][name] for r in rows),
                            immediate_losses=sum(g['immediate_loss'] for g in grades),
                            material_drop_at_least_pawn=sum(g['material_change'] is not None and
                                g['material_change'] <= -100 for g in grades),
                            material_comparisons=sum(g['material_change'] is not None for g in grades))
    result['same_ab_choice'] = sum(r['choices']['nnue'] == r['choices']['handcrafted'] for r in rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trajectories', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    paths = sorted((args.trajectories / 'games').glob('*.json'))
    config = json.loads((args.trajectories / 'config.json').read_text())
    if len(paths) != config['games'] or not paths:
        parser.error('the complete trajectory set is required')
    histories = {p.stem: json.loads(p.read_text())['moves'] for p in paths}
    manifest(args.out, dict(generator=config, trajectories=histories, revision=revision(),
                            rules='lishogi', repetitions=4, cap=PLY_CAP, student=sha(STUDENT),
                            points_scale='root mover expected points = 1 - child_score',
                            teacher=sha(args.checkpoint), teacher_search=TEACHER_SEARCH, teacher_seed=642,
                            ab_depth=3, qdepth=2, pvs=False, advance=2, fractions_after_opening=[0.125,0.5,0.875],
                            files={str(p):sha(p) for p in (Path(__file__).relative_to(RESEARCH.parent),
                                   'chushogi-ab','chushogi-gen','chushogi-az','az/eval_server.py','az/model.py',
                                   'research/match.py','research/experiments/searched_trajectories.py')},
                            affinity=sorted(os.sched_getaffinity(0)), threads=1, gpu='none'))
    scratch = args.trajectories.parent
    rows = []
    with ExitStack() as stack:
        port = stack.enter_context(eval_server(str(args.checkpoint), scratch))
        teacher = stack.enter_context(closing(Player('./chushogi-az', '', port=port)))
        ref = stack.enter_context(closing(Player('./chushogi-gen', '')))
        ref.cmd('rules lishogi', 'ok')
        engines = {n: ab_player(stack, m) for n,m in [('nnue',STUDENT), ('handcrafted','handcrafted')]}
        material = ab_player(stack, 'handcrafted', advance=0)
        for seed, moves in histories.items():
            path = args.out / f'{seed}.json'
            if not path.exists():
                indices = [10+(len(moves)-11)*k//8 for k in (1,4,7)]
                if len(set(indices)) != 3 or min(indices) < 10:
                    raise ValueError(f'too few post-opening plies in game {seed}')
                save(path, [audit(ref, teacher, engines, material, moves[:i], phase)
                            for i,phase in zip(indices, PHASES, strict=True)])
            rows.extend(json.loads(path.read_text()))
            print(f'{len(rows)} positions graded', flush=True)
    save(args.out/'summary.json', dict(all=metrics(rows), phases={
        phase: metrics([r for r in rows if r['phase']==phase]) for phase in PHASES}))


if __name__ == '__main__':
    main()
