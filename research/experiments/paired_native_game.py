"""Play a frozen opening pair with an independently specified native binary for each arm."""
from contextlib import ExitStack, closing
import os
from pathlib import Path
import sys
import time

from common import manifest, save, sha
from match import Player, USI, opening


def play(cfg, row, narrow_side, ref):
    moves, seen = opening(ref, len(row['moves']), row['seed'])
    if moves != row['moves'] or ref.cmd('sfen', 'sfen') != row['sfen']:
        raise ValueError('scheduled opening differs from referee replay')
    trace = []
    with ExitStack() as stack:
        sides = {}
        for width, side in ((16, narrow_side), (1024, 1-narrow_side)):
            p = stack.enter_context(closing(USI('./'+cfg['engines'][str(width)])))
            p.send('usi')
            p.read('usiok', time.monotonic()+10)
            net = cfg['networks'][str(width)][str(row['fit_seed'])]
            for name, value in [('EvalFile',net), *cfg['options'].items()]:
                p.send(f'setoption name {name} value {value}')
            p.ready()
            p.send('usinewgame')
            sides[side] = p
        while True:
            side = len(moves)%2
            p = sides[side]
            p.send('position startpos moves '+' '.join(moves))
            p.ready()
            start = time.monotonic()
            p.send(f"go movetime {cfg['ms']}")
            try:
                answer,diagnostics = p.read('bestmove',start+(cfg['ms']+cfg['grace_ms'])/1000)
            except TimeoutError:
                reason,winner = 'time',1-side
                break
            diagnostics['us'] = round((time.monotonic()-start)*1e6)
            trace.append(diagnostics)
            move = answer.split()[1]
            if move=='resign':
                reason,winner = 'resign',1-side
                break
            ref.cmd('move '+move,'ok')
            moves.append(move)
            status = ref.cmd('status','status').split()
            key = ' '.join(ref.cmd('sfen','sfen').split()[:3])
            seen[key] += 1
            if status[0]!='playing':
                reason,winner = status[0],{'sente':0,'gote':1}.get(status[-1])
                break
            if seen[key]>=cfg['occurrences'] or len(moves)>=cfg['cap']:
                reason = 'repetition' if seen[key]>=cfg['occurrences'] else 'moveLimit'
                winner = None
                break
    return dict(pair=row['pair'], side_a=narrow_side, opening=len(row['moves']), moves=moves,
                reason=reason, score=.5 if winner is None else int(winner==narrow_side), trace=trace)


def main():
    import json
    config_path, directory, pair, core = sys.argv[1:]
    cfg = json.loads(Path(config_path).read_text())
    row = cfg['openings'][int(pair)]
    directory = Path(directory)
    os.sched_setaffinity(0,[int(core)])
    names = ['chushogi-gen','research/paired_native_game.py','research/match.py','research/common.py','az/eval_match.py']
    for w in cfg['engines']:
        names.extend((cfg['engines'][w],cfg['networks'][w][str(row['fit_seed'])]))
    actual = {name:sha(name) for name in names}
    if any(cfg['files'][name]!=digest for name,digest in actual.items()):
        raise ValueError('runtime no longer matches frozen inputs')
    manifest(directory,dict(protocol=sha(config_path),pair=row['pair'],core=int(core),files=actual,
                            fit_seed=row['fit_seed'],engines=cfg['engines'],options=cfg['options'],ms=cfg['ms'],
                            grace_ms=cfg['grace_ms'],rules=cfg['rules'],opening_seed=row['seed']))
    with closing(Player('./chushogi-gen','')) as ref:
        ref.cmd('rules '+cfg['rules'],'ok')
        for narrow_side in (row['first_narrow_side'],1-row['first_narrow_side']):
            path = directory/f'game-{narrow_side}.json'
            if not path.exists():
                save(path,play(cfg,row,narrow_side,ref))
    save(directory/'summary.json',dict(pair=row['pair'],games=[
        sha(directory/f'game-{i}.json') for i in (0,1)]))


if __name__=='__main__':
    main()
