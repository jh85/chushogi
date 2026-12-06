"""Run the independent fixed-sample confirmation using the two frozen pilot exports."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import fcntl
import gzip
import json
import math
import os
import statistics
import subprocess
import sys
import time

import numpy as np
import supervision_transfer642 as pilot
from common import manifest, save, sha

prev, SNAP = pilot.prev, pilot.prev.SNAP
NAME = 'supervision-rematch642'
RUN, OUT = prev.ROOT/'research/runs'/NAME, prev.ROOT/'research/results'/NAME
DESIGN = Path(__file__).with_name(NAME+'.md')
A = pilot.OUT/'models/search-1234200.nnue'
B = SNAP/'prior-signed.nnue'
FIRST, BOOT, PAIRS = 1594200, 1604200, 970
CORES = list(pilot.CORES)


def prepare():
    pilot_cfg = prev.load(pilot.OUT/'config.json')
    checks = prev.load(pilot.OUT/'match-summary.json')
    for name,digest in pilot_cfg['files'].items():
        if sha(SNAP/name)!=digest:
            raise ValueError('changed snapshot '+name)
    assert checks['challenger']==sha(A) and checks['incumbent']==sha(B)
    fixed = dict(protocol=sha(DESIGN),driver=sha(__file__),pilot=sha(pilot.OUT/'match-summary.json'),
        revision=pilot_cfg['revision'],candidate=sha(A),incumbent=sha(B),files=pilot_cfg['files'],
        pairs=PAIRS,first_seed=FIRST,bootstrap=BOOT,resamples=50000,cores=CORES,ms=250,grace_ms=40,
        rules='lishogi',occurrences=4,cap=1000,threads=1,gpu='none',qdepth=2,options=pilot_cfg['options'])
    if (OUT/'config.json').exists():
        cfg = prev.load(OUT/'config.json')
        assert all(cfg[k]==v for k,v in fixed.items()) and len(cfg['paired_suite'])==PAIRS
        return cfg
    blocked,seeds = pilot.exclusions()
    for group in pilot_cfg['suites'].values():
        for r in group:
            blocked.add(pilot.sibling.input_key(r['sfen']))
            seeds.add(r['seed'])
    for row in pilot.study.read_archive(pilot.OUT/'test-plan.json.gz'):
        blocked.update(pilot.sibling.input_key(c['sfen']) for c in [row,*row['children']])
    with closing(prev.Player(str(SNAP/'chushogi-gen'),'')) as ref:
        ref.cmd('rules lishogi','ok')
        historical = set()
        for dataset in (pilot.BROAD,pilot.EARLIER,pilot.ROLLOUT):
            for row in pilot.study.read_archive(dataset):
                seed = row['seed']
                if seed in historical:
                    continue
                historical.add(seed)
                if dataset==pilot.BROAD:
                    moves=prev.load(prev.ROOT/'research/runs/sibling-train642/trajectories/games'/f'{seed}.json')['moves']
                else:
                    moves=row['moves']
                assert len(moves)>=10
                ref.cmd('position sfen '+prev.INITIAL+' moves '+' '.join(moves[:10]),'ok')
                blocked.add(pilot.sibling.input_key(ref.cmd('sfen','sfen')))
        suite,skipped = [],[]
        seed = FIRST
        while len(suite)<PAIRS:
            moves,_ = prev.opening(ref,10,seed)
            sfen = ref.cmd('sfen','sfen')
            key = pilot.sibling.input_key(sfen)
            if key in blocked or seed in seeds:
                skipped.append(seed)
            else:
                blocked.add(key)
                suite.append(dict(id=len(suite),seed=seed,moves=moves,sfen=sfen))
            seed+=1
    cfg = dict(fixed,paired_suite=suite,skipped=skipped,historical_games=len(historical))
    manifest(OUT,cfg)
    return cfg


def folder(pair):
    return RUN/'pairs'/f'{pair:04d}'


def start(pair,seed,core,cfg,foreign):
    path=folder(pair)
    path.mkdir(exist_ok=True,parents=True)
    if not (path/'dispatch.json').exists():
        save(path/'dispatch.json',dict(core=core,foreign_busy_cpus=foreign,unix=time.time()))
    if prev.load(path/'dispatch.json')['core']!=core:
        raise ValueError('changed core on resume')
    args=[sys.executable,'research/match.py',path,'--a',A,'--b',B.name,'--cpu',core,
          '--pairs',1,'--seed',seed,'--all-openings','--opening',10,'--ms',250,'--grace',40,'--qdepth',2]
    for side in ('--opt-a','--opt-b'):
        for opt in cfg['options']:
            args.extend([side,opt])
    with (path/'worker.log').open('a') as log:
        return subprocess.Popen(list(map(str,args)),cwd=SNAP,stdout=log,stderr=subprocess.STDOUT)


def ticks():
    # Subtract this run (including reaped descendants) from machine-wide busy CPU.
    counters=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:]))
    busy=sum(counters[i] for i in (0,1,2,5,6,7))
    tree={}
    for p in Path('/proc').glob('[0-9]*/stat'):
        try:
            f=p.read_text().rsplit(')',1)[1].split()
        except (FileNotFoundError,ProcessLookupError,PermissionError):
            continue
        tree[int(p.parent.name)]=(int(f[1]),sum(map(int,f[11:15])))
    owned={os.getpid()}
    while True:
        new={pid for pid,(parent,_) in tree.items() if parent in owned}-owned
        if not new:
            break
        owned.update(new)
    return time.monotonic(),busy-sum(tree[pid][1] for pid in owned)


def play(cfg):
    pending=[r for r in cfg['paired_suite'] if not (folder(r['id'])/'summary.json').exists()]
    active={}
    last=ticks()
    hz=os.sysconf('SC_CLK_TCK')
    while pending or active:
        time.sleep(6)
        for cpu,(p,pair) in list(active.items()):
            if p.poll() is None:
                continue
            if p.returncode:
                raise RuntimeError(f'worker exit {p.returncode} for pair {pair}, see {folder(pair)}/worker.log')
            del active[cpu]
        now=ticks()
        foreign=max(0,(now[1]-last[1])/hz/(now[0]-last[0]))
        last=now
        limit=min(len(CORES),max(0,math.floor(15-foreign)))
        for cpu in CORES:
            if not pending or len(active)>=limit:
                break
            if cpu in active:
                continue
            # Keep partially saved pairs on their original core across restarts.
            for i,row in enumerate(pending):
                dp=folder(row['id'])/'dispatch.json'
                if not dp.exists() or prev.load(dp)['core']==cpu:
                    break
            else:
                continue
            r=pending.pop(i)
            active[cpu]=(start(r['id'],r['seed'],cpu,cfg,round(foreign,2)),r['id'])


def summarize(cfg):
    games,blocks=[],[]
    for row in cfg['paired_suite']:
        pair=row['id']
        path=folder(pair)
        block=prev.load(path/'config.json')
        expected=dict(a=str(A),b=B.name,cpu=prev.load(path/'dispatch.json')['core'],pairs=1,ms=250,grace=40,
            seed=row['seed'],opening=10,all_openings=True,opt_a=cfg['options'],opt_b=cfg['options'],
            rules='lishogi',occurrences=4,cap=1000,qdepth=2,threads=1,gpu='none')
        assert all(block[k]==v for k,v in expected.items())
        for key,digest in block['files'].items():
            assert digest==(cfg['candidate'] if key==str(A) else cfg['files'][str((SNAP/key).relative_to(SNAP))])
        blocks.append(block)
        for side in (0,1):
            g=prev.load(path/f'game-0000-{side}.json')
            assert (g['opening'],g['moves'][:10],g['pair'],g['side_a'])==(10,row['moves'],0,side)
            games.append(dict(g,pair=pair,cpu=block['cpu']))
    scores=np.array([g['score'] for g in games])
    paired=scores.reshape(PAIRS,2).mean(axis=1)
    rng=np.random.default_rng(BOOT)
    dist=np.concatenate([rng.choice(paired,(500,PAIRS)).mean(axis=1) for _ in range(100)])
    ci=np.quantile(dist,[.025,.975]).tolist()
    result=dict(games=len(games),pairs=PAIRS,wins=int((scores==1).sum()),draws=int((scores==.5).sum()),
        losses=int((scores==0).sum()),score=float(scores.mean()),paired95=ci,reasons=dict(Counter(g['reason'] for g in games)),
        pair_wtl=[int((paired>.5).sum()),int((paired==.5).sum()),int((paired<.5).sum())],
        score_by_side=[float(scores[i::2].mean()) for i in (0,1)],candidate=cfg['candidate'],incumbent=cfg['incumbent'],
        bootstrap=BOOT,protocol=sha(OUT/'config.json'),promotion_supported=ci[0]>.5)
    for side,name in ((True,'candidate_play'),(False,'incumbent_play')):
        moves=[m for g in games for i,m in enumerate(g['trace'],g['opening']) if (i%2==g['side_a'])==side]
        result[name]=dict(median_nodes=statistics.median(m['nodes'] for m in moves),
            median_depth=statistics.median(m['depth'] for m in moves),decision_hours=sum(m['us'] for m in moves)/3.6e9,
            time_losses=sum(g['reason']=='time' and g['score']==int(not side) for g in games))
    tmp=OUT/'pending-match.gz'
    with tmp.open('wb') as fp, gzip.GzipFile(fileobj=fp,mode='wb',mtime=0) as stream:
        stream.write(json.dumps({'250':dict(config=dict(pairs=PAIRS,blocks=blocks),games=games,summary=result)},
            separators=(',',':')).encode())
    del games,blocks
    subprocess.run([sys.executable,'tests/ab_replay.py',tmp],cwd=SNAP,check=True)
    dest=OUT/'match-games.json.gz'
    tmp.replace(dest)
    save(OUT/'match-summary.json',dict(result,archive=sha(dest)))
    print(result,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--status']:
        print(len(list(RUN.glob('pairs/*/game-*.json'))),'/',2*PAIRS,'games,',
              len(list(RUN.glob('pairs/*/summary.json'))),'completed pairs',flush=True)
    elif not sys.argv[1:]:
        RUN.mkdir(exist_ok=True,parents=True)
        with (RUN/'run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert set(CORES)<=os.sched_getaffinity(0) and len({
                Path(f'/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list').read_text()
                for i in CORES})==len(CORES)
            cfg=prepare()
            print('Frozen',len(cfg['paired_suite']),'opening pairs',flush=True)
            play(cfg)
            summarize(cfg)
    else:
        raise SystemExit('use --status or no arguments')
