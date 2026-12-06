"""Resume the four stronger continuations of each frozen training decision."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
from multiprocessing import get_context
from multiprocessing.util import Finalize
from pathlib import Path
import fcntl
import gzip
import json
import os
import random
import sys
import time

import disagreement_rollouts642 as prev
from common import manifest, revision, save, sha

ROOT=prev.ROOT
OUT=ROOT/'research/results/strong-continuations642'
RUN=ROOT/'research/runs/strong-continuations642'
DESIGN=Path(__file__).with_name('strong-continuations642.md')
WORK=(240000,32)
BOOT=1554200
CORES=prev.CORES


def read_archive(path):
    with gzip.open(path,'rt') as stream:
        return json.load(stream)


def archive(path,rows):
    tmp=path.with_suffix('.tmp')
    tmp.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0))
    tmp.replace(path)


def ident(row):
    return f"{row['seed']}-w{row['window']}"


def preference(points):
    """Columns are the two assignments, rows are NNUE and AZ nominations."""
    a,b=[y-x for x,y in zip(*points,strict=True)]
    if a*b>0: return 'az' if a>0 else 'nnue'
    if a*b<0: return 'conflict'
    return 'both_tie' if a==b==0 else 'one_tie'


def plan():
    prior=prev.load(prev.OUT/'config.json')
    results=prev.load(prev.OUT/'offline.json')
    label_path=prev.OUT/'labels.json.gz'
    if (results['protocol']!=sha(prev.OUT/'config.json') or
        sha(label_path)!=results['labels'] or sha(prev.__file__)!=prior['driver']):
        raise ValueError('original archives or playing code changed')
    for name,h in prior['files'].items():
        if sha(prev.SNAP/name)!=h: raise ValueError(f'changed frozen snapshot file {name}')
    sources={r['seed']:r for r in prior['suites']['source']}
    old=read_archive(prev.OUT/'continuations.json.gz')
    old_games={(g['pair'],g['window'],g['child'],g['side_a']):g for g in old}
    rows=[]
    for r in read_archive(label_path):
        if r['split']!='train': continue
        s=sources[r['seed']]
        if s['split']!='train': raise ValueError('source game split mismatch')
        for j,ch in enumerate(r['children']):
            for side in (0,1):
                g=old_games[s['id'],r['window'],j,side]
                observed=g['score'] if side==r['ply']%2 else 1-g['score']
                if (g['seed'],g['work'],g['moves'][:g['opening']],observed)!=(
                    100*r['seed']+10*r['window']+side, list(prev.ROLLOUT),r['moves']+[ch['move']],
                    ch['mover_points_by_ab_side'][side]):
                    raise ValueError('original comparison mismatch')
        rows.append(dict(r,game_id=s['id']))
    if (len(rows)!=48 or len({ident(r) for r in rows})!=48 or
        Counter(Counter(r['seed'] for r in rows).values())!={2:24} or
        sum(preference([c['mover_points_by_ab_side'] for c in r['children']]) in ('az','nnue') for r in rows)!=6):
        raise ValueError('original training population mismatch')
    cfg=dict(protocol=sha(DESIGN),driver=sha(__file__),prior_config=sha(prev.OUT/'config.json'),
             prior_labels=sha(label_path),prior_continuations=sha(prev.OUT/'continuations.json.gz'),
             rules='lishogi',repetitions=4,cap=1000,files=prior['files'],cores=list(CORES),
             threads=1,gpu='none',cpu='Ryzen 9 9955HX',old_work=list(prev.ROLLOUT),new_work=list(WORK),
             keys=[ident(r) for r in rows],bootstrap_seed=BOOT,resamples=50000,
             decision=dict(min_strict=25,min_retained=4),revision=revision())
    manifest(OUT,cfg)
    return rows


def setup_worker(queue):
    core=queue.get()
    os.sched_setaffinity(0,[core])
    os.chdir(prev.SNAP)
    directory=RUN/f'cpu{core:02d}'
    directory.mkdir(exist_ok=True)
    global engines,referee
    stack=ExitStack()
    Finalize(None,stack.close,exitpriority=10)
    port=stack.enter_context(prev.eval_server('teacher.pt',directory))
    engines=prev.players(stack,port)
    referee=stack.enter_context(closing(prev.Player('./chushogi-gen','')))
    referee.cmd('rules lishogi','ok')


def receipt(r,child,side):
    return RUN/'games'/f'{ident(r)}-c{child}-s{side}.json'


def play(job):
    r,child,side=job
    path=receipt(r,child,side)
    if path.exists(): return
    seed=100*r['seed']+10*r['window']+side
    started=time.monotonic()
    game=prev.play_game(engines,referee,r['moves']+[r['children'][child]['move']],side,WORK,seed,r['game_id'])
    save(path,dict(game,window=r['window'],child=child,wall_seconds=time.monotonic()-started))


def collect(rows):
    games=[]
    results=[]
    with closing(prev.Player(str(prev.SNAP/'chushogi-gen'),'')) as ref:
        ref.cmd('rules lishogi','ok')
        for row in rows:
            children=[]
            rootpos='position sfen '+prev.INITIAL+' moves '+' '.join(row['moves'])
            ref.cmd(rootpos,'ok')
            if ref.cmd('sfen','sfen')!=row['sfen']: raise ValueError('root history mismatch')
            for j,c in enumerate(row['children']):
                new=[]
                prefix=row['moves']+[c['move']]
                ref.cmd(rootpos+' '+c['move'],'ok')
                if ref.cmd('sfen','sfen')!=c['sfen']: raise ValueError('child history mismatch')
                for side in (0,1):
                    g=prev.load(receipt(row,j,side))
                    if (g['child'],g['side_a'],g['window'],g['pair'],g['seed'],g['work'],g['opening'],g['moves'][:len(prefix)])!=(
                        j,side,row['window'],row['game_id'],100*row['seed']+10*row['window']+side,list(WORK),len(prefix),prefix):
                        raise ValueError('stronger game differs from plan')
                    prev.replay(g,ref)
                    new.append(g['score'] if side==row['ply']%2 else 1-g['score'])
                    games.append(g)
                children.append(dict(move=c['move'],sfen=c['sfen'],old=c['mover_points_by_ab_side'],strong=new))
            old_pref=preference([c['old'] for c in children])
            new_pref=preference([c['strong'] for c in children])
            results.append(dict(id=ident(row),seed=row['seed'],window=row['window'],ply=row['ply'],
                moves=row['moves'],sfen=row['sfen'],children=children,old=old_pref,strong=new_pref))
    archive(OUT/'games.json.gz',games)
    archive(OUT/'positions.json.gz',results)
    transitions=Counter((r['old'],r['strong']) for r in results)
    strict={'az','nnue'}
    new=sum(r['strong'] in strict for r in results)
    retained=sum(r['old']==r['strong'] and r['old'] in strict for r in results)
    reversed_count=sum(r['old'] in strict and r['strong'] in strict and r['old']!=r['strong'] for r in results)
    import numpy as np
    group=[[int(r['strong'] in strict)-int(r['old'] in strict) for r in results if r['seed']==s]
           for s in sorted({r['seed'] for r in results})]
    differences=np.mean(group,axis=1)
    draws=np.random.default_rng(BOOT).choice(differences,(50000,24)).mean(axis=1)
    cfg=prev.load(OUT/'config.json')
    order=['nnue','az','conflict','one_tie','both_tie']
    save(OUT/'decision.json',dict(protocol=sha(OUT/'config.json'),positions=sha(OUT/'positions.json.gz'),
        archive=sha(OUT/'games.json.gz'),total=len(results),games=len(games),strict=new,retained=retained,
        reversed=reversed_count,newly_strict=new-retained-reversed_count,
        changed_yield=float(differences.mean()),paired95=np.quantile(draws,[.025,.975]).tolist(),
        transition={a:{b:transitions[a,b] for b in order} for a in order},
        selected='rollouts' if new>=cfg['decision']['min_strict'] and retained>=cfg['decision']['min_retained'] else 'search',
        branches_by_reason=dict(Counter(g['reason'] for g in games)),
        decisions=sum(len(g['moves'])-g['opening']+int(g['reason']=='resign') for g in games),
        summed_worker_hours=sum(g['wall_seconds'] for g in games)/3600))
    print(f'{len(games)} verified; {new}/48 strict and {retained}/6 retained.',flush=True)


def run():
    RUN.mkdir(exist_ok=True,parents=True)
    (RUN/'games').mkdir(exist_ok=True)
    with (RUN/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows=plan()
        if not set(CORES)<=os.sched_getaffinity(0) or len({
            Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read_text() for c in CORES
        })!=len(CORES): raise ValueError('expected twelve physical CPU cores')
        jobs=[(r,c,s) for r in rows for c in (0,1) for s in (0,1) if not receipt(r,c,s).exists()]
        random.Random(BOOT).shuffle(jobs)
        if jobs:
            ctx=get_context('spawn')
            queue=ctx.Queue()
            for core in CORES: queue.put(core)
            with ProcessPoolExecutor(len(CORES),mp_context=ctx,initializer=setup_worker,initargs=(queue,)) as pool:
                for _ in pool.map(play,jobs): pass
        collect(rows)


if __name__=='__main__':
    if sys.argv[1:]==['--status']:
        print(len(list((RUN/'games').glob('*.json'))),'/ 192 stronger games saved')
    elif not sys.argv[1:]: run()
    else: raise SystemExit('use --status or no arguments')
