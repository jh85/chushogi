"""Generate and label an independent, same-teacher confirmation panel."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import fcntl
import hashlib
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import double_games642 as data
from common import manifest, save, sha

NAME = 'nonlinear-early642'
ROOT, SNAP = data.ROOT, data.SNAP
OUT, RUN = ROOT/'research/results'/NAME, ROOT/'research/runs'/NAME
SOURCE = RUN/'trajectories'
FIRST, GAMES, QUOTAS = 1814200, 192, (16,110,129,129)
CORES = tuple(range(6,16))
sibling, pilot, read, key = data.sibling, data.pilot, data.read, data.key


def exclusions(ref):
    blocked, seeds = data.exclusions(ref)
    for archive in (data.OUT/'labels.json.gz',pilot.OUT/'labels.json.gz'):
        for r in sibling.read_archive(archive):
            seeds.add(r['seed'])
            blocked.update(key(v['sfen']) for v in [r,*r['children']])
    for archive in (data.OUT/'source-games.json.gz',pilot.OUT/'trajectories.json.gz'):
        for seed, game in sibling.read_archive(archive).items():
            seeds.add(int(seed))
            ref.cmd('position sfen '+pilot.INITIAL+' moves '+' '.join(game['moves'][:10]),'ok')
            blocked.add(key(ref.cmd('sfen','sfen')))
    return blocked,seeds


def make_plan():
    old = read(data.OUT/'config.json')
    expected = dict(old['source'],games=GAMES,seed=FIRST)
    if read(SOURCE/'config.json')!=expected:
        raise ValueError('Changed source game policy')
    for n,h in old['files'].items():
        p = SNAP/n if (n.startswith('az/') or n.startswith('chushogi-')) else ROOT/n
        if sha(p)!=h:
            raise ValueError('Changed teacher dependency '+n)
    if sha(SNAP/'teacher.pt')!=old['teacher'] or sha(pilot.NET)!=old['incumbent']:
        raise ValueError('Wrong teacher or nominating network')
    hashes = {str(s):sha(SOURCE/'games'/f'{s}.json') for s in range(FIRST,FIRST+GAMES)}
    cfg = dict(driver=sha(__file__),design=sha(Path(__file__).with_name(NAME+'.md')),
               previous=sha(data.OUT/'config.json'),generator=expected,teacher=old['teacher'],
               source_receipts=hashes,cores=list(CORES),quotas=list(QUOTAS),
               sibling_worker=sha(sibling.__file__),exclusions_driver=sha(data.__file__))
    dest = OUT/'panel'
    manifest(dest,cfg)
    path = dest/'roots.json.gz'
    if (dest/'freeze/config.json').exists():
        frozen = read(dest/'freeze/config.json')
        if frozen['protocol']!=sha(dest/'config.json') or frozen['roots']!=sha(path):
            raise ValueError('Changed root plan')
        return sibling.read_archive(path)
    with closing(pilot.Player('./chushogi-gen','')) as ref:
        ref.cmd('rules lishogi','ok')
        blocked,seeds = exclusions(ref)
        if not seeds.isdisjoint(range(FIRST,FIRST+GAMES)):
            raise ValueError('Confirmation game seed already used')
        openings = set()
        sibling.SOURCE,sibling.SEED,sibling.GAMES = SOURCE,FIRST,GAMES
        games,pool = sibling.replay_sources(ref,openings)
        opening_keys = {key(s+' 1') for s in openings}
        if len(opening_keys)!=GAMES or not opening_keys.isdisjoint(blocked):
            raise ValueError('Confirmation opening already used')
        historical_hash = hashlib.sha256(b''.join(sorted(blocked))).hexdigest()
        nblocked = len(blocked)
        blocked.update(opening_keys)
        rng = random.Random(FIRST)
        counts,plan = Counter(),[]
        for (lo,hi,_,phase),quota in zip(pilot.QUOTAS,QUOTAS,strict=True):
            options = {s:[x for x in pool[s] if lo<=x[0]<hi] for s in sorted(games)}
            options = {s:v for s,v in options.items() if v}
            for v in options.values():
                rng.shuffle(v)
            accepted = 0
            while accepted < quota and options:
                least = min(counts[s] for s in options)
                s = rng.choice([s for s in options if counts[s]==least])
                ply,board = options[s].pop()
                if not options[s]:
                    del options[s]
                if key(board) in blocked:
                    continue
                ref.cmd('position sfen '+board,'ok')
                moves = ref.cmd('legal','legal').split()
                child_boards = {pilot.after(ref,board,m)[0] for m in moves}
                inputs = {key(c) for c in child_boards} | {key(board)}
                if len(child_boards)<3 or len(inputs)!=len(child_boards)+1 or inputs & blocked:
                    continue
                plan.append(dict(seed=s,ply=ply,sfen=board,phase=phase,split='confirmation'))
                blocked.update(inputs)
                counts[s]+=1
                accepted+=1
            if accepted != quota:
                raise ValueError(f'Unfilled ply band {lo}–{hi}')
        rng.shuffle(plan)
        for i,r in enumerate(plan):
            r['id']=i
        pilot.archive(path,plan)
        pilot.archive(dest/'source-games.json.gz',games)
        manifest(dest/'freeze',dict(protocol=sha(dest/'config.json'),roots=sha(path),
                games=sha(dest/'source-games.json.gz'),used_games=len(counts),historical_inputs=nblocked,
                historical_hash=historical_hash,unique_source_openings=len(opening_keys)))
    return plan


def label(job):
    sibling.RUN,sibling.SOURCE=RUN,SOURCE
    core,_,roots = job
    start=time.monotonic()
    sibling.worker(job)
    return dict(core=core,roots=len(roots),seconds=time.monotonic()-start)


def panel():
    os.chdir(SNAP)
    subprocess.run(['taskset','-c','6-15',sys.executable,str(Path(data.__file__).with_name('searched_trajectories.py')),
                    str(SOURCE),'--games',str(GAMES),'--seed',str(FIRST),'--workers',str(len(CORES))],check=True)
    plan = make_plan()
    (RUN/'labels').mkdir(exist_ok=True)
    remaining = [r for r in plan if not (RUN/'labels'/f"{r['id']:04d}.json").exists()]
    print('Frozen roots',len(plan),'remaining',len(remaining),flush=True)
    start = time.monotonic()
    if remaining:
        jobs = [(c,SNAP/'teacher.pt',remaining[i::len(CORES)]) for i,c in enumerate(CORES) if i<len(remaining)]
        with ProcessPoolExecutor(len(jobs)) as pool:
            lanes = list(pool.map(label,jobs))
        save(RUN/f'label-time-{time.time_ns()}.json',dict(lanes=lanes,elapsed=time.monotonic()-start))
    rows = [read(RUN/'labels'/f"{r['id']:04d}.json") for r in plan]
    keys = set()
    for r,row in zip(plan,rows,strict=True):
        if any(row[k]!=v for k,v in r.items()) or len(row['children'])!=3:
            raise ValueError('Labeled position differs from plan')
        rowkeys = {key(c['sfen']) for c in [row,*row['children']]}
        if len(rowkeys)!=4 or rowkeys & keys:
            raise ValueError('Repeated confirmation input')
        keys.update(rowkeys)
        for child in row['children']:
            if set(child['labels'])!={'64','256'}:
                raise ValueError('Wrong teacher budget')
            for budget,lab in child['labels'].items():
                src,search,points = lab['source'],lab['search'],lab['points']
                if src=='board_or_history':
                    ok = search is None and points==child['terminal_points']
                elif src=='referee_one_ply_loss':
                    ok = bool(child['immediate_winning_reply']) and points==0
                else:
                    ok = (abs(points+search['root_score']-1)<1e-8 and
                          (src=='teacher_mate' and search['proven_mate'] or src=='search' and search['visits']==int(budget)))
                if not ok or not 0<=points<=1:
                    raise ValueError('Invalid mover perspective or budget')
    dest=OUT/'panel'
    pilot.archive(dest/'labels.json.gz',rows)
    save(dest/'labels.json',dict(freeze=sha(dest/'freeze/config.json'),labels=sha(dest/'labels.json.gz'),
        roots=len(rows),games=len({r['seed'] for r in rows}),effective_inputs=len(keys),
        ordinary=sum(data.ordinary(c) for r in rows for c in r['children'])))
    print('Confirmation labels verified.',flush=True)


if __name__=='__main__':
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'panel.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        panel()
