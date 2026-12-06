"""Prepare and label the 2,048-root game-disjoint iteration-642 experiment."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, wait
from contextlib import ExitStack, closing
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import sibling_pilot642 as pilot
from common import manifest, revision, save, sha
from distill642_games import vector_key

ROOT = pilot.ROOT
RUN = ROOT / 'research/runs/sibling-train642'
OUT = ROOT / 'research/results/sibling-train642'
SOURCE = RUN / 'trajectories'
SEED = 1144200
MATCH_SEED = 1154200
PAIRS = 240
GAMES = 1024
QUOTAS = {'train': [70, 476, 546, 546], 'validation': [18, 118, 137, 137]}
CPUS = pilot.CPUS
CHECKPOINT = Path('/home/ei/Downloads/iter_0642.pt')


def input_key(sfen):
    return hashlib.sha256(repr(vector_key(sfen)).encode()).digest()


def read_archive(path):
    with gzip.open(path, 'rt') as f:
        return json.load(f)


def exclusions(ref):
    protected = pilot.protected_boards(ref)
    old = read_archive(pilot.OUT / 'labels.json.gz')
    for row in old:
        protected.update(pilot.board_key(c['sfen']) for c in [row, *row['children']])
    for g in read_archive(pilot.OUT / 'trajectories.json.gz').values():
        ref.cmd('position sfen ' + pilot.INITIAL + ' moves ' + ' '.join(g['moves'][:10]), 'ok')
        protected.add(pilot.board_key(ref.cmd('sfen', 'sfen')))
    suite = []
    for seed in range(MATCH_SEED, MATCH_SEED + PAIRS):
        moves, _ = pilot.opening(ref, 10, seed)
        sfen = ref.cmd('sfen', 'sfen')
        key = pilot.board_key(sfen)
        if key in protected:
            raise ValueError(f'duplicate reserved match opening {seed}')
        protected.add(key)
        suite.append(dict(seed=seed, moves=moves, sfen=sfen))
    manifest(OUT / 'openings', dict(positions=suite))
    return protected


def replay_sources(ref, protected):
    games, pool = {}, defaultdict(list)
    for seed in range(SEED, SEED + GAMES):
        record = pilot.load(SOURCE / 'games' / f'{seed}.json')
        path = SOURCE / f'{seed}.tsv'
        if record['seed'] != seed or sha(path) != record['data_sha256']:
            raise ValueError(f'source mismatch for {seed}')
        samples = {int(s.split()[3])-1:s for s, *_ in (x.split('\t') for x in path.read_text().splitlines())}
        ref.cmd('position sfen ' + pilot.INITIAL, 'ok')
        counts = Counter([pilot.board_key(pilot.INITIAL)])
        status = 'playing'
        for ply, move in enumerate(record['moves'], 1):
            if status != 'playing':
                raise ValueError(f'source continued after ending at {seed}/{ply}')
            ref.cmd('move ' + move, 'ok')
            sfen = ref.cmd('sfen', 'sfen')
            key = pilot.board_key(sfen)
            counts[key] += 1
            status = ref.cmd('status', 'status')
            if status == 'playing' and (counts[key] >= 4 or ply >= 1000):
                status = 'repetition' if counts[key] >= 4 else 'moveLimit'
            if ply == 10:
                if key in protected:
                    raise ValueError(f'opening overlap at {seed}')
                protected.add(key)
            if ply in samples:
                if samples[ply] != sfen or status != 'playing':
                    raise ValueError(f'invalid source position at {seed}/{ply}')
                pool[seed].append((ply, sfen))
        if status != record['status'] or len(samples) != len(pool[seed]):
            raise ValueError(f'invalid source game {seed}')
        games[seed] = dict(status=status, moves=record['moves'])
    return games, pool


def prepare(checkpoint):
    cfg = pilot.load(pilot.OUT / 'config.json')
    files = {path:sha(ROOT / path) for path in cfg['files']}
    if files != cfg['files'] or sha(checkpoint) != cfg['teacher'] or sha(pilot.NET) != cfg['incumbent']:
        raise ValueError('teacher, engine or labeling configuration differs from pilot')
    gen = pilot.load(SOURCE / 'config.json')
    if gen != {**cfg['generator'], 'games':GAMES, 'seed':SEED, 'revision':revision()}:
        raise ValueError('unexpected generation configuration')
    rng = random.Random(SEED)
    seeds = list(range(SEED, SEED + GAMES))
    rng.shuffle(seeds)
    splits = {'validation': sorted(seeds[:205]), 'train': sorted(seeds[205:])}
    manifest(OUT, dict(generator=gen, teacher=cfg['teacher'], incumbent=cfg['incumbent'],
                       label_files=files, driver=sha(__file__), rules=cfg['generator']['rules'],
                       budgets=cfg['child_budgets'], root_budget=64, teacher_seed=642,
                       teacher_search=pilot.TEACHER_SEARCH, cpus=list(CPUS), gpu='none',
                       split_games=splits, quotas=QUOTAS, pilot_labels=sha(pilot.OUT/'labels.json.gz'),
                       match_seed=MATCH_SEED, match_opening_pairs=PAIRS))
    with closing(pilot.Player('./chushogi-gen', '')) as ref:
        ref.cmd('rules lishogi', 'ok')
        protected = exclusions(ref)
        games, pool = replay_sources(ref, protected)
        pilot.archive(OUT / 'trajectories.json.gz', games)
        forbidden = {input_key(key+' 1') for key in protected}
        roots_seen, other_split, plan = set(), set(), []
        for group, ids in splits.items():
            count = Counter()
            this_split = set()
            for (start, end, _, phase), quota in zip(pilot.QUOTAS, QUOTAS[group], strict=True):
                options = {}
                for seed in ids:
                    choices = [(ply, s) for ply,s in pool[seed] if start <= ply < end]
                    if choices:
                        rng.shuffle(choices)
                        options[seed] = choices
                accepted = 0
                while accepted < quota and options:
                    least = min(count[s] for s in options)
                    seed = rng.choice([s for s in options if count[s] == least])
                    ply, sfen = options[seed].pop()
                    if not options[seed]:
                        del options[seed]
                    key = input_key(sfen)
                    if key in forbidden or key in other_split or key in roots_seen:
                        continue
                    ref.cmd('position sfen '+sfen, 'ok')
                    moves = ref.cmd('legal', 'legal').split()
                    boards = {pilot.after(ref, sfen, m)[0] for m in moves}
                    if len(boards) < 3:
                        continue
                    keys = {input_key(child) for child in boards}
                    if not keys.isdisjoint(forbidden) or not keys.isdisjoint(other_split):
                        continue
                    roots_seen.add(key)
                    this_split.update(keys)
                    this_split.add(key)
                    plan.append(dict(seed=seed, ply=ply, phase=phase, split=group, sfen=sfen))
                    count[seed] += 1
                    accepted += 1
                if accepted != quota:
                    raise ValueError(f'insufficient {group} roots at plies {start}–{end-1}')
            other_split.update(this_split)
    rng.shuffle(plan)
    for i, row in enumerate(plan):
        row['id'] = i
    manifest(OUT / 'roots', dict(positions=plan))
    return plan


def worker(job):
    cpu, checkpoint, roots = job
    os.sched_setaffinity(0, [cpu])
    lane = RUN / f'cpu{cpu}'
    lane.mkdir(exist_ok=True)
    with ExitStack() as stack:
        port = stack.enter_context(pilot.eval_server(str(checkpoint), lane))
        az = stack.enter_context(closing(pilot.Player('./chushogi-az', '', port=port)))
        ref = stack.enter_context(closing(pilot.Player('./chushogi-gen', '')))
        ref.cmd('rules lishogi', 'ok')
        ab = pilot.ab_player(stack, str(pilot.NET))
        for r in roots:
            path = RUN / 'labels' / f"{r['id']:04d}.json"
            if not path.exists():
                moves = pilot.load(SOURCE / 'games' / f"{r['seed']}.json")['moves'][:r['ply']]
                save(path, pilot.measure_root(r, moves, ref, az, ab))


def status():
    n = len(list((RUN/'labels').glob('*.json')))
    g = len(list((SOURCE/'games').glob('*.json')))
    m = len(list((RUN/'match').glob('cpu*/game-*.json')))
    print(f'{g}/{GAMES} source games, {n}/2048 roots labeled, {m}/{2*PAIRS} match games')
    if (OUT/'training'/'summary.json').exists():
        report = pilot.load(OUT/'training'/'summary.json')
        print('Selected export:', report['selected'])
    if (OUT/'match'/'summary.json').exists():
        print(json.dumps(pilot.load(OUT/'match'/'summary.json'), indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    p.add_argument('--status', action='store_true')
    args = p.parse_args()
    if args.status:
        status()
        return
    os.chdir(ROOT)
    if not set(CPUS) <= os.sched_getaffinity(0):
        raise ValueError('expected CPUs 4–7')
    (RUN/'labels').mkdir(parents=True, exist_ok=True)
    with (RUN/'label.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = prepare(args.checkpoint.resolve())
        print(f'{len(plan)} roots fixed; starting four workers', flush=True)
        started = time.monotonic()
        with ProcessPoolExecutor(len(CPUS)) as pool:
            pending = {pool.submit(worker, (cpu, args.checkpoint.resolve(), plan[i::len(CPUS)]))
                       for i,cpu in enumerate(CPUS)}
            while pending:
                finished, pending = wait(pending, timeout=60)
                for future in finished:
                    future.result()
                status()
        rows = [pilot.load(RUN/'labels'/f"{r['id']:04d}.json") for r in plan]
        for row, r in zip(rows, plan, strict=True):
            if any(row[k] != v for k,v in r.items()) or len({c['sfen'] for c in row['children']}) != 3:
                raise ValueError('label identity differs from plan')
            for child in row['children']:
                if set(child['labels']) != {'64','256'}:
                    raise ValueError('missing search budget')
                for budget, label in child['labels'].items():
                    result = label['search']
                    if not 0 <= label['points'] <= 1:
                        raise ValueError('invalid expected points')
                    if label['source'] == 'board_or_history':
                        if result is not None or label['points'] != child['terminal_points']:
                            raise ValueError('incorrect terminal label')
                    elif label['source'] == 'referee_one_ply_loss':
                        if not child['immediate_winning_reply'] or label['points'] != 0:
                            raise ValueError('missing winning reply')
                    elif abs(label['points'] + result['root_score'] - 1) > 1e-8:
                        raise ValueError('incorrect teacher perspective')
                    elif label['source'] == 'search' and result['visits'] != int(budget):
                        raise ValueError('unexpected ordinary search budget')
        pilot.archive(OUT/'labels.json.gz', rows)
        save(OUT/'summary.json', dict(all=pilot.summarize(rows), labels_sha256=sha(OUT/'labels.json.gz'),
                                      split={s:pilot.summarize([r for r in rows if r['split']==s]) for s in QUOTAS}))
        print('Labeling complete; seconds in this invocation', time.monotonic()-started, flush=True)


if __name__ == '__main__':
    main()
