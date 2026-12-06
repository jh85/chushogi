"""Expand the iteration-842 teacher labels to 1,024 train / 127 dev roots."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
import fcntl
import gzip
import json
import os
from pathlib import Path
import random
import time

import nonlinear_early_panel642 as panel
import scale742_data as old
import scale742_fit as oldfit
from common import manifest, save, sha

pilot = panel.pilot
ROOT = old.ROOT
TEACHER = ROOT/'research/runs/teachers/f362a57b7202ef11aa4410485ec06ee43ac16bc3c8b9766f93eb128472b72994/iter_0842.pt'
TEACHER_SHA = 'f362a57b7202ef11aa4410485ec06ee43ac16bc3c8b9766f93eb128472b72994'
PILOT_OUT = ROOT/'research/results/teacher842-pilot'
RUN = ROOT/'research/runs/teacher842-scaleup'
OUT = ROOT/'research/results/teacher842-scaleup'
CPUS = (28, 30)
SEED = 842769
TRAIN_EXTRA_QUOTAS = ((10,100,203), (100,250,203), (250,500,202), (500,1001,160))


def select(rows, quotas, seed, excluded):
    rng = random.Random(seed)
    used = set(excluded)
    chosen = {}
    scarcity = {(lo, hi): len({r['seed'] for r in rows
                               if lo <= r['ply'] < hi and r['seed'] not in used})
                for lo, hi, _ in quotas}
    for lo, hi, count in sorted(quotas, key=lambda q: scarcity[(q[0], q[1])]):
        pool = [r for r in rows if lo <= r['ply'] < hi and r['seed'] not in used]
        rng.shuffle(pool)
        band = []
        for row in pool:
            if row['seed'] in used:
                continue
            used.add(row['seed'])
            band.append(dict(seed=row['seed'], ply=row['ply'], sfen=row['sfen'],
                             phase='early' if hi <= 100 else 'middle' if hi <= 500 else 'late'))
            if len(band) == count:
                break
        if len(band) != count:
            raise ValueError(f'not enough unused game-disjoint roots in ply band {lo}:{hi}')
        chosen[(lo, hi)] = band
    result = []
    for lo, hi, _ in quotas:
        result.extend(chosen[(lo, hi)])
    return result


def worker(job):
    cpu, roots = job
    started = time.monotonic()
    os.sched_setaffinity(0, [cpu])
    lane = RUN/f'cpu{cpu}'
    lane.mkdir(parents=True, exist_ok=True)
    completed = 0
    with ExitStack() as stack:
        port = stack.enter_context(pilot.eval_server(str(TEACHER), lane))
        az = stack.enter_context(closing(pilot.Player('./chushogi-az', '', port=port)))
        ref = stack.enter_context(closing(pilot.Player('./chushogi-gen', '')))
        ref.cmd('rules lishogi', 'ok')
        ab = pilot.ab_player(stack, str(pilot.NET))
        for root in roots:
            path = RUN/'labels'/f"{root['id']:04d}.json"
            if path.exists():
                continue
            shard = (root['seed']-old.FIRST)//old.GAMES
            source = old.RUN/f'shard-{shard:03d}/source'
            game = pilot.load(source/'games'/f"{root['seed']}.json")
            row = pilot.measure_root(root, game['moves'][:root['ply']], ref, az, ab)
            save(path, row)
            completed += 1
    return dict(cpu=cpu, seconds=time.monotonic()-started, roots=len(roots), newly_labeled=completed)


def main():
    if sha(TEACHER) != TEACHER_SHA:
        raise ValueError('iteration-842 checkpoint hash mismatch')
    (RUN/'labels').mkdir(parents=True, exist_ok=True)
    with (RUN/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior_config = json.loads((PILOT_OUT/'config.json').read_text())
        prior_plan = json.loads((PILOT_OUT/'plan.json').read_text())
        with gzip.open(PILOT_OUT/'labels.json.gz', 'rt') as f:
            prior_labels = json.load(f)
        train_rows = oldfit.load_rows('full')
        dev_rows = oldfit.load_rows('development')
        prior_train = prior_plan[:prior_config['train_roots']]
        prior_dev = prior_plan[prior_config['train_roots']:]
        if len(prior_train) != 256 or len(prior_dev) != 64 or len(prior_labels) != 320:
            raise ValueError('unexpected frozen teacher pilot dimensions')
        train_games = {r['seed'] for r in prior_train}
        dev_games = {r['seed'] for r in prior_dev}
        if train_games & dev_games:
            raise ValueError('prior training and validation games overlap')
        extra_train = select(train_rows, TRAIN_EXTRA_QUOTAS, SEED, train_games | dev_games)
        # Use every remaining validation game once. Strict per-phase quotas
        # cannot be satisfied here because the original pilot already consumed
        # the small late-game pool and several games span multiple phase bands.
        available = {}
        for row in dev_rows:
            if row['seed'] not in dev_games | train_games:
                available.setdefault(row['seed'], []).append(row)
        rng = random.Random(SEED+1)
        extra_dev = []
        for game in sorted(available):
            row = rng.choice(available[game])
            extra_dev.append(dict(seed=row['seed'], ply=row['ply'], sfen=row['sfen'],
                                  phase='late' if row['ply'] >= 500 else
                                  'middle' if row['ply'] >= 100 else 'early'))
        if len(extra_train) != 768 or len(extra_dev) != len({r['seed'] for r in dev_rows} - dev_games):
            raise ValueError('unexpected scale-up selection size')
        train_plan = [dict(r) for r in prior_train] + extra_train
        dev_plan = [dict(r) for r in prior_dev] + extra_dev
        for i, root in enumerate(train_plan):
            root['id'] = i
        for i, root in enumerate(dev_plan, start=len(train_plan)):
            root['id'] = i
        if len(train_plan) != 1024 or len(dev_plan) != 127:
            raise ValueError('scale-up must contain 1,024 training and 127 validation roots')
        if {r['seed'] for r in train_plan} & {r['seed'] for r in dev_plan}:
            raise ValueError('scale-up training and validation games overlap')
        plan = train_plan + dev_plan
        source_games = {r['seed'] for r in plan}
        data_cfg = dict(driver=sha(__file__), parent_pilot=sha(PILOT_OUT/'config.json'),
            parent_labels=sha(PILOT_OUT/'labels.json.gz'), teacher=TEACHER_SHA,
            rules='lishogi', search=pilot.TEACHER_SEARCH, teacher_seed=642,
            train_roots=len(train_plan), development_roots=len(dev_plan),
            train_games=sorted({r['seed'] for r in train_plan}),
            development_games=sorted({r['seed'] for r in dev_plan}),
            source_data={'full': sha(old.OUT/'full.json.gz'),
                         'development': sha(old.OUT/'development.json.gz')},
            source_games={str(s): sha(old.RUN/f"shard-{(s-old.FIRST)//old.GAMES:03d}/source/games"/f'{s}.json')
                          for s in sorted(source_games)},
            training_quotas={'prior': 256, 'additional':[list(q) for q in TRAIN_EXTRA_QUOTAS]},
            development='all 127 game-disjoint source validation games; prior 64 retained; one root per game',
            cpu_workers=list(CPUS), root_budget=64, child_budgets=[64,256],
            incumbent_network=sha(pilot.NET), evaluation='value plus sibling ranking',
            sampling_seed=SEED)
        manifest(OUT, data_cfg)
        plan_path = OUT/'plan.json'
        if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
            raise ValueError('frozen scale-up plan changed')
        save(plan_path, plan)
        # Reuse the exact pilot labels, remapping only their sequential IDs.
        prior_by_root = {(r['seed'], r['ply'], r['sfen']): row
                         for r, row in zip(prior_plan, prior_labels, strict=True)}
        for root in plan:
            path = RUN/'labels'/f"{root['id']:04d}.json"
            if path.exists():
                continue
            old_row = prior_by_root.get((root['seed'], root['ply'], root['sfen']))
            if old_row is not None:
                row = dict(old_row)
                row['id'] = root['id']
                save(path, row)
        os.chdir(old.SNAP)
        with ProcessPoolExecutor(len(CPUS)) as pool:
            workers = list(pool.map(worker, [(cpu, plan[i::len(CPUS)])
                                             for i, cpu in enumerate(CPUS)]))
        rows = [pilot.load(RUN/'labels'/f"{root['id']:04d}.json") for root in plan]
        for spec, row in zip(plan, rows, strict=True):
            if any(row.get(k) != v for k, v in spec.items()) or len(row['children']) != 3:
                raise ValueError('labeled root differs from frozen scale-up plan')
            if any(set(child['labels']) != {'64', '256'} for child in row['children']):
                raise ValueError('missing 64/256 teacher labels')
        pilot.archive(OUT/'labels.json.gz', rows)
        report = dict(protocol=sha(OUT/'config.json'), plan=sha(plan_path),
            labels=sha(OUT/'labels.json.gz'), training=pilot.summarize(rows[:len(train_plan)]),
            development=pilot.summarize(rows[len(train_plan):]), workers=workers,
            note='Validation roots are game-disjoint from training and excluded from NNUE updates.')
        save(OUT/'summary.json', report)
        print(json.dumps({k:v for k,v in report.items() if k not in ('protocol','plan','labels')}, indent=2))


if __name__ == '__main__':
    main()
