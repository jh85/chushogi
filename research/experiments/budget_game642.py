"""Play one color-reversed pair with separate search limits for challenger and control."""
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import sys
import time

from common import manifest, save, sha
from match import Player, USI, opening


def start(stack, cfg, arm, seed):
    width = str(arm['width'])
    engine = stack.enter_context(closing(USI('./' + cfg['engines'][width])))
    engine.send('usi')
    engine.read('usiok', time.monotonic() + 10)
    options = dict(EvalFile=cfg['networks'][width][str(seed)], **cfg['options'])
    for name, value in options.items():
        engine.send(f'setoption name {name} value {value}')
    engine.ready()
    engine.send('usinewgame')
    return engine


def search(engine, arm, cfg, moves):
    kind, value = arm['kind'], arm['value']
    engine.send('position startpos moves ' + ' '.join(moves))
    engine.ready()
    start_time = time.monotonic()
    engine.send(f'go {kind} {value}')
    timeout = (value + cfg['grace_ms']) / 1000 if kind == 'movetime' else cfg['watchdog_s']
    try:
        answer, trace = engine.read('bestmove', start_time + timeout)
    except TimeoutError:
        if kind == 'nodes':
            raise RuntimeError('Node search exceeded watchdog; incomplete game must be retried')
        return None, None
    trace.update(us=round((time.monotonic()-start_time)*1e6), kind=kind, budget=value)
    if trace['nodes'] < 0 or (kind == 'nodes' and trace['nodes'] > value):
        raise ValueError('Engine violated the registered node cap')
    return answer.split()[1], trace


def play(cfg, row, side_a, ref):
    moves, seen = opening(ref, len(row['moves']), row['seed'])
    if moves != row['moves'] or ref.cmd('sfen', 'sfen') != row['sfen']:
        raise ValueError('Opening differs from schedule')
    trace = []
    with ExitStack() as stack:
        arms = {side_a: cfg['challenger'], 1-side_a: cfg['control']}
        players = {side: start(stack, cfg, arm, row['fit_seed']) for side,arm in arms.items()}
        while True:
            side = len(moves) % 2
            move, turn = search(players[side], arms[side], cfg, moves)
            if turn is None:
                reason, winner = 'time', 1-side
                break
            trace.append(turn)
            if move == 'resign':
                reason, winner = 'resign', 1-side
                break
            ref.cmd('move ' + move, 'ok')
            moves.append(move)
            status = ref.cmd('status', 'status').split()
            key = ' '.join(ref.cmd('sfen', 'sfen').split()[:3])
            seen[key] += 1
            if status[0] != 'playing':
                reason, winner = status[0], {'sente': 0, 'gote': 1}.get(status[-1])
                break
            if seen[key] >= cfg['occurrences'] or len(moves) >= cfg['cap']:
                reason = 'repetition' if seen[key] >= cfg['occurrences'] else 'moveLimit'
                winner = None
                break
    return dict(pair=row['pair'], side_a=side_a, opening=len(row['moves']), moves=moves, trace=trace,
                reason=reason, score=.5 if winner is None else int(winner == side_a))


def receipt(cfg, row, protocol, core):
    names = {'research/paired_native_game.py','research/common.py','research/match.py',
             'az/eval_match.py','chushogi-gen'}
    for arm in (cfg['challenger'], cfg['control']):
        width = str(arm['width'])
        names.update((cfg['engines'][width], cfg['networks'][width][str(row['fit_seed'])]))
    return dict(protocol=protocol, core=core, pair=row['pair'], opening_seed=row['seed'],
                fit_seed=row['fit_seed'], challenger=cfg['challenger'], control=cfg['control'],
                rules=cfg['rules'], options=cfg['options'], files={n:cfg['files'][n] for n in names})


def main(config_path, directory, pair, core):
    cfg = json.loads(Path(config_path).read_bytes())
    row = cfg['openings'][int(pair)]
    core = int(core)
    if core not in cfg['cores'] or row['pair'] != int(pair):
        raise ValueError('Unregistered dispatch')
    os.sched_setaffinity(0, [core])
    block = receipt(cfg, row, sha(config_path), core)
    if any(sha(n) != digest for n,digest in block['files'].items()):
        raise ValueError('Runtime differs from registered inputs')
    directory = Path(directory)
    manifest(directory, block)
    with closing(Player('./chushogi-gen','')) as ref:
        ref.cmd('rules ' + cfg['rules'], 'ok')
        for color in (row['first_challenger_side'], 1-row['first_challenger_side']):
            path = directory / f'game-{color}.json'
            if not path.exists():
                save(path, play(cfg, row, color, ref))
    save(directory/'summary.json', dict(pair=row['pair'], games=[
        sha(directory/f'game-{color}.json') for color in (0,1)]))


if __name__ == '__main__':
    main(*sys.argv[1:])
