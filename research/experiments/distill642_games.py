"""Generate and partition the three-source corpus for the iteration 642 width experiment."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import manifest, revision, save, sha
from match import eval_server, opening, Player, PLY_CAP, USI
from train import features
from distill_eval import evaluate

CHECKPOINT = 'e3650200b807855e6c596c31854b04e97c642833612c47da2f658649f4903c3e'
NNUE = 'research/models/az542-signed16.nnue'
ROOT = Path('research/runs/distill642')
START = 864200
SOURCES = ('handcrafted', 'nnue', 'az')
SPLITS = [('fit', 384, (16667, 16667, 16666)), ('validation', 48, (1500,)*3),
          ('test', 48, (1500,)*3)]
LANES = 12


def schedule():
    games = []
    for split, count, _ in SPLITS:
        for i in range(count):
            games.append((START+len(games), split, SOURCES[i % 3], (i//3) % 2))
    return games


def player(stack, kind, port, seed):
    az = kind == 'az'
    engine = USI('./chushogi-az' if az else './chushogi-ab')
    stack.callback(engine.close)
    engine.send('usi')
    engine.read('usiok', time.monotonic()+20)
    options = (dict(Eval='pipe', EvalPort=port, Sims=2, Batch=1, MateNodes=0, ProbeDepth=0,
                    Seed=seed, PerpetualCheckGuard='false', OpeningSamplingPlies=0, Rules='lishogi')
               if az else dict(EvalFile=NNUE if kind=='nnue' else 'handcrafted', QDepth=1))
    for key, val in options.items():
        engine.send(f'setoption name {key} value {val}')
    engine.ready()
    engine.send('usinewgame')
    return engine


def play(seed, split, kind, side, port):
    path = ROOT/'pool'/f'{seed}.json'
    if path.exists():
        return
    with ExitStack() as stack:
        ref = Player('./chushogi-gen', '')
        stack.callback(ref.close)
        ref.cmd('rules lishogi', 'ok')
        moves, seen = opening(ref, 10, seed)
        engines = [player(stack, kind if c == side else 'handcrafted', port, seed) for c in (0,1)]
        positions = []
        while True:
            sfen = ref.cmd('sfen', 'sfen')
            positions.append(sfen)
            stm = len(moves) % 2
            eng = engines[stm]
            eng.send('position startpos moves ' + ' '.join(moves))
            eng.send('go nodes 2' if kind=='az' and stm==side else 'go depth 2')
            response, _ = eng.read('bestmove', time.monotonic()+120)
            move = response.split()[1]
            ref.cmd('move '+move, 'ok')
            moves.append(move)
            reason = ref.cmd('status','status')
            key = ' '.join(ref.cmd('sfen','sfen').split()[:3])
            seen[key] += 1
            if reason != 'playing':
                break
            if seen[key] >= 4 or len(moves) >= PLY_CAP:
                reason = 'repetition' if seen[key]>=4 else 'moveLimit'
                break
        save(path, dict(seed=seed, split=split, source=kind, side=side, moves=moves,
                        status=reason, candidates=positions))


def run_lane(lane, checkpoint):
    jobs = schedule()[lane::LANES]
    pending = [job for job in jobs if not (ROOT/'pool'/f'{job[0]}.json').exists()]
    with ExitStack() as stack:
        port = None
        if any(job[2]=='az' for job in pending):
            port = stack.enter_context(eval_server(checkpoint, ROOT/f'lane{lane}'))
        for job in pending:
            play(*job, port)


def vector_key(sfen):
    # Effective signed input after opposing rows cancel. Ignore the move number.
    counts = Counter()
    for row in features(sfen):
        counts[abs(row)] += 1 if row > 0 else -1
    return tuple(sorted((row,n) for row,n in counts.items() if n))


def partition():
    seen = set()
    games = schedule()
    counts = {}
    pool_hash = hashlib.sha256()
    for seed, *_ in games:
        pool_hash.update(bytes.fromhex(sha(ROOT/'pool'/f'{seed}.json')))
    base = dict(rules='lishogi', cap=1000, repeat=4, pool=pool_hash.hexdigest(),
                sampling='seeded round-robin across games within each source, unique effective signed inputs',
                source_target='unused; middle column is handcrafted static score', generator=sha(__file__))
    for directory, group in [('train-games',games[:432]),('test-games',games[432:])]:
        out = ROOT/directory
        manifest(out, dict(**base, seed=group[0][0], games=len(group),
                           validation_seeds=[s for s,split,_,_ in group if split=='validation']))
        (out/'games').mkdir(exist_ok=True)
        for split, _, quotas in SPLITS:
            for kind, quota in zip(SOURCES,quotas):
                records = [json.loads((ROOT/'pool'/f'{s}.json').read_text())
                           for s,sp,k,_ in group if (sp,k)==(split,kind)]
                if not records:
                    continue
                order = random.Random(records[0]['seed'])
                order.shuffle(records)
                samples = {g['seed']:[] for g in records}
                for g in records:
                    order.shuffle(g['candidates'])
                taken = 0
                while taken < quota:
                    last = taken
                    for g in records:
                        while g['candidates']:
                            sfen = g['candidates'].pop()
                            key = vector_key(sfen)
                            if key not in seen:
                                seen.add(key)
                                samples[g['seed']].append(sfen)
                                taken += 1
                                break
                        if taken == quota:
                            break
                    if taken == last:
                        raise RuntimeError(f'insufficient independent inputs for {split}/{kind}: {taken}/{quota}')
                counts[f'{split}/{kind}'] = taken
                for g in records:
                    del g['candidates']
                    seed = g['seed']
                    sfens = sorted(samples[seed], key=lambda s:int(s.split()[-1]))
                    static = evaluate('handcrafted',sfens) if sfens else []
                    path = out/f'{seed}.tsv'
                    tmp = path.with_suffix('.tmp')
                    tmp.write_text(''.join(f'{s}\t{v}\tNA\n' for s,v in zip(sfens,static,strict=True)))
                    tmp.replace(path)
                    save(out/'games'/f'{seed}.json', dict(**g, rows=len(sfens), data_sha256=sha(path)))
    save(ROOT/'counts.json',counts)
    print(counts,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--lane',type=int,choices=range(LANES),help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.lane is not None:
        run_lane(a.lane,a.checkpoint)
        return
    if sha(a.checkpoint) != CHECKPOINT:
        raise ValueError('this experiment pins iteration 642')
    manifest(ROOT, dict(checkpoint=CHECKPOINT, step=128600, nnue=sha(NNUE), start=START,
                        splits=json.loads(json.dumps(SPLITS)), sources=list(SOURCES), lanes=LANES,
                        cpus=list(range(LANES)), random_opening_plies=10, ab_depth=2, qdepth=1, az_sims=2,
                        seed_alternates_source_color=True, rules='lishogi', cap=1000, repeat=4,
                        revision=revision(), files={f:sha(f) for f in [__file__, 'chushogi-ab','chushogi-az',
                        'chushogi-gen','research/match.py','az/eval_server.py','az/model.py']}))
    (ROOT/'pool').mkdir(exist_ok=True)
    def worker(lane):
        d=ROOT/f'lane{lane}'
        d.mkdir(exist_ok=True)
        env=dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        with (d/'worker.log').open('a') as log:
            subprocess.run(['taskset','-c',str(lane),sys.executable,__file__,str(a.checkpoint),
                            '--lane',str(lane)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(LANES) as pool:
        list(pool.map(worker, range(LANES)))
    partition()


if __name__=='__main__':
    main()
