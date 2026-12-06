"""Relabel 256 training and 64 game-disjoint validation roots with teacher 842."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
import fcntl
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

import nonlinear_early_panel642 as panel
import scale742_data as old
import scale742_fit as oldfit
from common import manifest, save, sha

pilot = panel.pilot

ROOT = old.ROOT
TEACHER = ROOT/'research/runs/teachers/f362a57b7202ef11aa4410485ec06ee43ac16bc3c8b9766f93eb128472b72994/iter_0842.pt'
TEACHER_SHA = 'f362a57b7202ef11aa4410485ec06ee43ac16bc3c8b9766f93eb128472b72994'
RUN = ROOT/'research/runs/teacher842-pilot'
OUT = ROOT/'research/results/teacher842-pilot'
CPUS = (28, 30)
TRAIN_QUOTAS = ((10,100,64), (100,250,64), (250,500,64), (500,1001,64))
DEV_QUOTAS = ((10,100,20), (100,250,19), (250,500,18), (500,1001,7))
SEED = 842256


def select(rows, quotas, seed):
    rng = random.Random(seed)
    used_games, selected = set(), []
    # Select the scarcest ply bands first so earlier bands cannot consume the
    # small number of game-disjoint late-game validation examples.
    scarcity = { (lo,hi):len({r['seed'] for r in rows if lo <= r['ply'] < hi})
                 for lo,hi,_ in quotas }
    chosen = {}
    for lo, hi, count in sorted(quotas,key=lambda q:scarcity[(q[0],q[1])]):
        pool = [r for r in rows if lo <= r['ply'] < hi and r['seed'] not in used_games]
        rng.shuffle(pool)
        band=[]
        for r in pool:
            if r['seed'] in used_games:
                continue
            used_games.add(r['seed'])
            band.append(dict(seed=r['seed'], ply=r['ply'], sfen=r['sfen'],
                             phase='early' if hi <= 100 else 'middle' if hi <= 500 else 'late'))
            if len(band) == count:
                break
        if len(band) != count:
            raise ValueError(f'not enough distinct source games in ply band {lo}:{hi}')
        chosen[(lo,hi)]=band
    for lo,hi,_ in quotas:
        selected.extend(chosen[(lo,hi)])
    for i,row in enumerate(selected):
        row['id']=i
    return selected


def worker(job):
    cpu, roots = job
    started=time.monotonic()
    os.sched_setaffinity(0, [cpu])
    lane = RUN/f'cpu{cpu}'
    lane.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        port = stack.enter_context(pilot.eval_server(str(TEACHER), lane))
        az = stack.enter_context(closing(pilot.Player('./chushogi-az','',port=port)))
        ref = stack.enter_context(closing(pilot.Player('./chushogi-gen','')))
        ref.cmd('rules lishogi','ok')
        ab = pilot.ab_player(stack,str(pilot.NET))
        for r in roots:
            path=RUN/'labels'/f"{r['id']:04d}.json"
            if path.exists():
                continue
            shard=(r['seed']-old.FIRST)//old.GAMES
            source=old.RUN/f'shard-{shard:03d}/source'
            game=pilot.load(source/'games'/f"{r['seed']}.json")
            moves=game['moves'][:r['ply']]
            row=pilot.measure_root(r,moves,ref,az,ab)
            save(path,row)
    return dict(cpu=cpu,seconds=time.monotonic()-started,roots=len(roots))


def main():
    if sha(TEACHER) != TEACHER_SHA:
        raise ValueError('iteration-842 checkpoint hash mismatch')
    (RUN/'labels').mkdir(parents=True,exist_ok=True)
    with (RUN/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        training=oldfit.load_rows('full')
        development=oldfit.load_rows('development')
        train_plan=select(training,TRAIN_QUOTAS,SEED)
        dev_plan=select(development,DEV_QUOTAS,SEED+1)
        train_games={r['seed'] for r in train_plan}
        dev_games={r['seed'] for r in dev_plan}
        if train_games & dev_games:
            raise ValueError('train and validation source games overlap')
        for i,r in enumerate(dev_plan):
            r['id']=len(train_plan)+i
        plan=train_plan+dev_plan
        data_cfg=dict(driver=sha(__file__),teacher=TEACHER_SHA,
            rules='lishogi',search=pilot.TEACHER_SEARCH,teacher_seed=642,
            train_roots=len(train_plan),development_roots=len(dev_plan),
            source_data={'full':sha(old.OUT/'full.json.gz'),'development':sha(old.OUT/'development.json.gz')},
            train_ids=[r['id'] for r in train_plan],development_ids=[r['id'] for r in dev_plan],
            train_games=sorted(train_games),development_games=sorted(dev_games),
            source_games={str(s):sha(old.RUN/f'shard-{(s-old.FIRST)//old.GAMES:03d}/source/games'/f'{s}.json')
                          for s in sorted(train_games|dev_games)},
            quotas={'training':[list(q) for q in TRAIN_QUOTAS],'development':[list(q) for q in DEV_QUOTAS]},
            cpu_workers=list(CPUS),root_budget=64,child_budgets=[64,256],
            incumbent_network=sha(pilot.NET),evaluation='value plus sibling ranking',sampling_seed=SEED)
        manifest(OUT,data_cfg)
        plan_path=OUT/'plan.json'
        if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
            raise ValueError('frozen 842 pilot plan changed')
        save(plan_path,plan)
        os.chdir(old.SNAP)
        with ProcessPoolExecutor(len(CPUS)) as pool:
            workers=list(pool.map(worker,[(cpu,plan[i::len(CPUS)]) for i,cpu in enumerate(CPUS)]))
        rows=[pilot.load(RUN/'labels'/f"{r['id']:04d}.json") for r in plan]
        for spec,row in zip(plan,rows,strict=True):
            if any(row.get(k)!=v for k,v in spec.items()) or len(row['children'])!=3:
                raise ValueError('labeled root differs from frozen plan')
            if any(set(c['labels']) != {'64','256'} for c in row['children']):
                raise ValueError('missing 64/256 teacher labels')
        pilot.archive(OUT/'labels.json.gz',rows)
        report=dict(protocol=sha(OUT/'config.json'),plan=sha(plan_path),labels=sha(OUT/'labels.json.gz'),
                    training=pilot.summarize(rows[:len(train_plan)]),
                    development=pilot.summarize(rows[len(train_plan):]),
                    workers=workers,
                    note='Pilot only; validation is for model selection and must not enter NNUE training.')
        save(OUT/'summary.json',report)
        print(json.dumps({k:v for k,v in report.items() if k not in ('protocol','plan','labels')},indent=2))


if __name__=='__main__':
    main()
