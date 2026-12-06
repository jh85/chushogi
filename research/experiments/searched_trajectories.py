"""Generate reproducible engine-play trajectories in the existing NNUE trainer format."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import manifest, revision, save, sha
from match import Player, PLY_CAP, USI, opening


def search(engine, depth):
    deadline = time.monotonic() + 120
    engine.send(f'go depth {depth}')
    info, _ = engine.read('info', deadline)
    reply, _ = engine.read('bestmove', deadline)
    fields = info.split()
    score = fields.index('score')
    if fields[score + 1] != 'cp':
        raise ValueError(f'unexpected search score in {info}')
    return int(fields[score + 2]), reply.split()[1]


def generate(out, seed):
    path = out / f'{seed}.tsv'
    log = out / 'games' / f'{seed}.json'
    if log.exists() and path.exists():
        return
    start = time.monotonic()
    rows = []
    with ExitStack() as stack:
        referee = Player('./chushogi-gen', '')
        stack.callback(referee.close)
        engine = USI('./chushogi-ab')
        stack.callback(engine.close)
        engine.send('setoption name QDepth value 1')
        engine.ready()
        moves, seen = opening(referee, 10, seed)
        sfen = referee.cmd('sfen', 'sfen')
        while True:
            engine.send('position startpos moves ' + ' '.join(moves))
            if (len(moves) - 10) % 7 == 0:
                engine.send('eval')
                static, _ = engine.read('eval', time.monotonic() + 30)
                target, _ = search(engine, 1)
                rows.append(f'{sfen}\t{static.split()[1]}\t{target}\n')
            _, move = search(engine, 2)
            referee.cmd('move ' + move, 'ok')
            moves.append(move)
            sfen = referee.cmd('sfen', 'sfen')
            status = referee.cmd('status', 'status')
            key = ' '.join(sfen.split()[:3])
            seen[key] += 1
            if status != 'playing':
                break
            if seen[key] >= 4 or len(moves) >= PLY_CAP:
                status = 'repetition' if seen[key] >= 4 else 'moveLimit'
                break
    tmp = path.with_suffix('.tmp')
    tmp.write_text(''.join(rows))
    tmp.replace(path)
    save(log, dict(seed=seed, moves=moves, status=status, rows=len(rows),
                   elapsed_seconds=time.monotonic() - start, data_sha256=sha(path)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--games', type=int, default=8)
    p.add_argument('--seed', type=int, default=710000)
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    if args.games < 2 or args.workers < 1 or args.seed < 0:
        p.error('need at least two games, one worker and a nonnegative seed')
    manifest(args.out, dict(rules='lishogi', repeat=4, cap=PLY_CAP, games=args.games,
                            seed=args.seed, revision=revision(), engine=sha('chushogi-ab'),
                            referee=sha('chushogi-gen'), generator=sha(__file__),
                            match_module=sha('research/match.py'), player_module=sha('az/eval_match.py'),
                            policy='10 uniform legal opening plies, then depth 2 QDepth 1 handcrafted',
                            target='STM cp depth=1 qdepth=1 handcrafted, full game history',
                            first_sample_ply=10, stride=7, advance=2, threads=1, pvs=False))
    (args.out / 'games').mkdir(exist_ok=True)
    seeds = range(args.seed, args.seed + args.games)
    start = time.monotonic()
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda seed: generate(args.out, seed), seeds))
    logs = [json.loads((args.out / 'games' / f'{s}.json').read_text()) for s in seeds]
    print(f'{len(logs)} games, {sum(r["rows"] for r in logs)} labels, '
          f'{sum(len(r["moves"]) for r in logs)} plies, '
          f'{time.monotonic() - start:.2f}s this invocation')


if __name__ == '__main__':
    main()
