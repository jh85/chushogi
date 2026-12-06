"""Build deterministic, resumable searched sibling corpora with the frozen 742 teacher."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import fcntl
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import nonlinear_early_panel642 as previous
from common import manifest, revision, save, sha

ROOT, SNAP = previous.ROOT, previous.SNAP
sibling, pilot, read, key = previous.sibling, previous.pilot, previous.read, previous.key
ordinary = previous.data.ordinary
NAME = 'scale742'
RUN, OUT = ROOT/'research/runs'/NAME, ROOT/'research/results'/NAME
DESIGN = Path(__file__).with_name(NAME+'.md')
TEACHER = read(ROOT/'research/results/teacher-742/config.json')['sha256']
CHECKPOINT = ROOT/'research/runs/teachers'/TEACHER/'iter_0742.pt'
CORES = (2,3,4,5,6,7,9,10,14,15)
FIRST, GAMES, ROOTS, PILOT = 1900000,64,256,48
SEEDS = (1234200,1234201,1234202)
SIZES = {'small':10000,'full':50000}


def identity():
    old = read(previous.data.OUT/'config.json')
    for name,digest in old['files'].items():
        root = SNAP if name.startswith(('az/','chushogi-')) else ROOT
        if sha(root/name)!=digest:
            raise ValueError('Changed labeling dependency '+name)
    if sha(CHECKPOINT)!=TEACHER or sha(pilot.NET)!=old['incumbent']:
        raise ValueError('Incorrect teacher or nominator')
    return dict(design=sha(DESIGN),driver=sha(__file__),revision=revision(),teacher=TEACHER,
                search=old['teacher_search'],search_seed=642,files=old['files'],rules='lishogi',
                generator=old['source'],sibling_driver=sha(sibling.__file__),
                exclusion_driver=sha(previous.__file__),cores=list(CORES),first=FIRST,games=GAMES,
                seeds=list(SEEDS),targets=SIZES,matched_steps=3648,extended_steps=14592)


def initial_exclusions(ref):
    path = OUT/'exclusions.json.gz'
    receipt = OUT/'exclusions/config.json'
    if not receipt.exists():
        blocked,seeds = previous.exclusions(ref)
        for row in sibling.read_archive(previous.OUT/'panel/labels.json.gz'):
            seeds.add(row['seed'])
            blocked.update(key(r['sfen']) for r in [row,*row['children']])
        for game in sibling.read_archive(previous.OUT/'panel/source-games.json.gz').values():
            ref.cmd('position sfen '+pilot.INITIAL+' moves '+' '.join(game['moves'][:10]),'ok')
            blocked.add(key(ref.cmd('sfen','sfen')))
        pilot.archive(path,dict(inputs=sorted(k.hex() for k in blocked),seeds=sorted(seeds)))
        manifest(receipt.parent,dict(config=sha(OUT/'config.json'),keys=sha(path)))
    if read(receipt)!=dict(config=sha(OUT/'config.json'),keys=sha(path)):
        raise ValueError('Changed exclusions')
    raw=sibling.read_archive(path)
    return {bytes.fromhex(k) for k in raw['inputs']},set(raw['seeds'])


def split(shard):
    if shard in (1,3):
        return 'development'
    return 'test' if shard in (2,4) else 'training'


def shard_plan(shard,folder,blocked,seeds,ref):
    first = FIRST+GAMES*shard
    source = folder/'source'
    planfile = folder/'plan.json.gz'
    if not (folder/'freeze/config.json').exists():
        args=[sys.executable,str(Path(__file__).with_name('searched_trajectories.py')),str(source),
              '--seed',str(first),'--games',str(GAMES),'--workers',str(len(CORES))]
        subprocess.run(['taskset','-c',','.join(map(str,CORES)),*args],cwd=SNAP,check=True)
        expected=dict(read(OUT/'config.json')['generator'],games=GAMES,seed=first)
        if read(source/'config.json')!=expected or not seeds.isdisjoint(range(first,first+GAMES)):
            raise ValueError('Unexpected source cohort')
        sibling.SOURCE,sibling.GAMES,sibling.SEED=source,GAMES,first
        openings=set()
        games,pool=sibling.replay_sources(ref,openings)
        open_keys={key(o+' 1') for o in openings}
        if len(open_keys)!=GAMES or open_keys & blocked:
            raise ValueError('Source opening collision')
        rng=random.Random(first)
        seen=set()
        counts=Counter()
        plan=[]
        for lo,hi,goal in [(500,1000,11),(250,500,75),(100,250,85),(10,100,85),(10,1000,ROOTS)]:
            options={s:[p for p in pool[s] if lo<=p[0]<hi] for s in sorted(games)}
            options={s:v for s,v in options.items() if v}
            for choices in options.values():
                rng.shuffle(choices)
            accepted=0
            while len(plan)<ROOTS and accepted<goal and options:
                fewest=min(counts[s] for s in options)
                s=rng.choice([s for s in options if counts[s]==fewest])
                ply,board=options[s].pop()
                if not options[s]:
                    del options[s]
                k=key(board)
                if k in seen or k in blocked or k in open_keys:
                    continue
                ref.cmd('position sfen '+board,'ok')
                legal=ref.cmd('legal','legal').split()
                children=set()
                for move in legal:
                    children.add(pilot.after(ref,board,move)[0])
                    if len(children)>=3:
                        break
                if len(children)<3:
                    continue
                seen.add(k)
                counts[s]+=1
                accepted+=1
                plan.append(dict(seed=s,ply=ply,sfen=board,split=split(shard)))
        if len(plan)!=ROOTS:
            raise ValueError('Too few roots in source shard')
        rng.shuffle(plan)
        for i,row in enumerate(plan):
            row['id']=shard*ROOTS+i
        pilot.archive(planfile,plan)
        manifest(folder/'freeze',dict(protocol=sha(OUT/'config.json'),plan=sha(planfile),
            source=sha(source/'config.json'),games={str(s):sha(source/'games'/f'{s}.json') for s in games},
            openings=sorted(k.hex() for k in open_keys)))
    frozen=read(folder/'freeze/config.json')
    if (frozen['plan']!=sha(planfile) or frozen['protocol']!=sha(OUT/'config.json')
            or frozen['source']!=sha(source/'config.json') or any(sha(source/'games'/(s+'.json'))!=h for s,h in frozen['games'].items())):
        raise ValueError('Changed source or plan')
    opens={bytes.fromhex(h) for h in frozen['openings']}
    if opens & blocked or not seeds.isdisjoint(range(first,first+GAMES)):
        raise ValueError('Duplicate source material')
    blocked.update(opens)
    seeds.update(range(first,first+GAMES))
    return sibling.read_archive(planfile)


def worker(job):
    core,folder,roots=job
    sibling.RUN,sibling.SOURCE=folder,folder/'source'
    sibling.worker((core,CHECKPOINT,roots))


def label(folder,rows):
    labels=folder/'labels'
    labels.mkdir(exist_ok=True)
    missing=[r for r in rows if not (labels/f"{r['id']:04d}.json").exists()]
    if missing:
        jobs=[(c,folder,missing[i::len(CORES)]) for i,c in enumerate(CORES) if i<len(missing)]
        with ProcessPoolExecutor(len(jobs)) as pool:
            list(pool.map(worker,jobs))
    result=[]
    for spec in rows:
        r=read(labels/f"{spec['id']:04d}.json")
        if any(r[k]!=v for k,v in spec.items()) or len(r['children'])!=3:
            raise ValueError('Wrong labeled root')
        for c in r['children']:
            if set(c['labels'])!={'64','256'}:
                raise ValueError('Missing teacher labels')
            for budget,lab in c['labels'].items():
                t=lab['search']
                source,v=lab['source'],lab['points']
                if source=='board_or_history':
                    ok=t is None and c['terminal_points']==v
                elif source=='referee_one_ply_loss':
                    ok=bool(c['immediate_winning_reply']) and v==0
                else:
                    ok=(abs(v+t['root_score']-1)<1e-8 and (source=='teacher_mate' and t['proven_mate']
                                                           or source=='search' and t['visits']==int(budget)))
                if not ok or not 0<=v<=1:
                    raise ValueError('Invalid target or teacher budget')
        result.append(r)
    return result


def seal(name,rows):
    receipt=OUT/name/'config.json'
    archive=OUT/(name+'.json.gz')
    if receipt.exists():
        cfg=read(receipt)
        if cfg['data']!=sha(archive) or cfg['protocol']!=sha(OUT/'config.json'):
            raise ValueError('Sealed dataset changed')
        return
    pilot.archive(archive,rows)
    manifest(receipt.parent,dict(protocol=sha(OUT/'config.json'),data=sha(archive),
        roots=len(rows),ordinary=sum(ordinary(c) for r in rows for c in r['children']),
        games=len({r['seed'] for r in rows}),teacher=TEACHER))


def build():
    manifest(OUT,identity())
    datasets={k:[] for k in ('small','full','development','test')}
    totals=Counter()
    os.chdir(SNAP)
    with closing(pilot.Player('./chushogi-gen','')) as ref:
        ref.cmd('rules lishogi','ok')
        blocked,seeds=initial_exclusions(ref)
        shard=0
        while totals['full']<SIZES['full']:
            folder=RUN/f'shard-{shard:03d}'
            folder.mkdir(exist_ok=True)
            plan=shard_plan(shard,folder,blocked,seeds,ref)
            batches=[plan[:PILOT],plan[PILOT:]] if shard==0 else [plan]
            for rows in batches:
                start=time.monotonic()
                response=label(folder,rows)
                if shard==0 and rows[0]['id']==0 and not (OUT/'pilot.json').exists():
                    save(OUT/'pilot.json',dict(teacher=TEACHER,roots=len(rows),
                         ordinary=sum(ordinary(c) for r in response for c in r['children']),
                         elapsed_seconds=time.monotonic()-start,cores=list(CORES)))
                for r in response:
                    inputs={key(v['sfen']) for v in [r,*r['children']]}
                    if len(inputs)!=4 or inputs & blocked:
                        continue
                    blocked.update(inputs)
                    n=sum(ordinary(c) for c in r['children'])
                    if split(shard)=='training':
                        if not n:
                            continue
                        for name,target in SIZES.items():
                            if totals[name]+n<=target:
                                datasets[name].append(r)
                                totals[name]+=n
                                if totals[name]==target:
                                    seal(name,datasets[name])
                        if len(datasets['small'])==32:
                            seal('warm',datasets['small'])
                    else:
                        name=split(shard)
                        datasets[name].append(r)
                        totals[name]+=n
                save(OUT/'progress.json',dict(shard=shard,last_root=rows[-1]['id'],
                     ordinary=dict(totals),roots={k:len(v) for k,v in datasets.items()}))
                print('shard',shard,'last',rows[-1]['id'],'ordinary',dict(totals),flush=True)
            if shard in (3,4):
                seal(split(shard),datasets[split(shard)])
            shard+=1
    if not {r['id'] for r in datasets['small']}<={r['id'] for r in datasets['full']}:
        raise ValueError('10k cohort is not nested')
    save(OUT/'data-complete.json',dict(shards=shard,sets={n:sha(OUT/n/'config.json') for n in datasets}))


if __name__=='__main__':
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'data.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        build()
