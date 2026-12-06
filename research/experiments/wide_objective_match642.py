"""Run the fixed, seed-balanced head-to-head on the archived 1,024-channel exports."""
import argparse
from contextlib import closing
import fcntl
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import double_games642 as corpus
import promoted_vs_az642 as clocks
from common import manifest, revision, save, sha
from match import INITIAL, Player, opening

ROOT = corpus.ROOT
NAME = 'wide-objective-match642'
OUT, RUN = ROOT/'research/results'/NAME, ROOT/'research/runs'/NAME
SNAP = RUN/'snapshot'
MODELS = ROOT/'research/results/wide-objective642'
EXPORTS = ROOT/'research/runs/wide-objective642'
BUILD = ROOT/'research/runs/independent-width642/build-1024'
SEEDS = (1234200,1234201,1234202)
PAIRS, FIRST, BOOT = 240,1684200,1694200
CORES = list(range(4,16))
OPTIONS = ['Advance=2','PVS=false','FastQLeaf=false','RootGuardNodes=2000']
read = corpus.read


def model(arm,seed):
    return f'{arm}-{seed}.nnue'


def freeze():
    old = read(MODELS/'config.json')
    if old['seeds']!=list(SEEDS) or old['endpoint']!=32 or read(MODELS/'summary.json')['protocol']!=sha(MODELS/'config.json'):
        raise ValueError('changed wide training protocol')
    files = {n:ROOT/n for n in ('research/match.py','research/common.py','az/eval_match.py','tests/ab_replay.py','chushogi-gen')}
    files.update({n:BUILD/n for n in ('Makefile','chushogi-ab')})
    files.update({str(p.relative_to(BUILD)):p for p in (BUILD/'src').rglob('*') if p.suffix in ('.cpp','.h')})
    if sha(files['chushogi-ab'])!=old['native'] or sha(files['chushogi-gen'])!=read(corpus.OUT/'config.json')['source']['referee']:
        raise ValueError('changed wide native executable or training referee')
    for arm in ('value','joint'):
        for seed in SEEDS:
            tag=f'w1024-s{seed}'
            rec=read(MODELS/arm/tag/'epoch-32.json')
            path=EXPORTS/arm/'epoch-32'/(tag+'.nnue')
            if (rec['arm'],rec['seed'],rec['epoch'],rec['protocol'],rec['network'])!=(arm,seed,32,sha(MODELS/'config.json'),sha(path)):
                raise ValueError('frozen endpoint mismatch')
            files[model(arm,seed)]=path
    digests={}
    for n,src in files.items():
        dst=SNAP/n
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():
            tmp=dst.with_suffix(dst.suffix+'.tmp')
            shutil.copy2(src,tmp)
            tmp.chmod(tmp.stat().st_mode & ~0o222)
            tmp.replace(dst)
        digests[n]=sha(src)
        if sha(dst)!=digests[n]:
            raise ValueError('snapshot mismatch: '+n)
    return digests


def openings():
    rows,skipped=[],[]
    with closing(Player(str(SNAP/'chushogi-gen'),'')) as ref:
        ref.cmd('rules lishogi','ok')
        blocked,seeds=corpus.exclusions(ref)
        for row in corpus.sibling.read_archive(corpus.OUT/'labels.json.gz'):
            blocked.update(corpus.key(c['sfen']) for c in [row,*row['children']])
            seeds.add(row['seed'])
        for path in sorted((corpus.SOURCE/'games').glob('*.json')):
            g=read(path)
            seeds.add(g['seed'])
            ref.cmd('position sfen '+INITIAL+' moves '+' '.join(g['moves'][:10]),'ok')
            blocked.add(corpus.key(ref.cmd('sfen','sfen')))
        for i,s in enumerate(SEEDS):
            rows.append(dict(pair=i,seed=FIRST-3+i,fit_seed=s,moves=[],sfen=INITIAL,
                             first_arm=('value','joint')[i%2],sample='initial'))
        seed=FIRST
        for i in range(PAIRS):
            while True:
                moves,_=opening(ref,10,seed)
                sfen=ref.cmd('sfen','sfen')
                key=corpus.key(sfen)
                if seed not in seeds and key not in blocked:
                    break
                skipped.append(seed)
                seed+=1
            rows.append(dict(pair=len(rows),seed=seed,fit_seed=SEEDS[i%3],moves=moves,sfen=sfen,
                             first_arm=('value','joint')[i//3%2],sample='primary'))
            seeds.add(seed)
            blocked.add(key)
            seed+=1
    return rows,skipped


def prepare():
    cfg=dict(design=sha(Path(__file__).with_name(NAME+'.md')),driver=sha(__file__),revision=revision(),
             files=freeze(),training=sha(MODELS/'summary.json'),cores=CORES,training_seeds=list(SEEDS),
             pairs=PAIRS,initial_pairs=3,ms=250,grace_ms=40,qdepth=2,options=OPTIONS,threads=1,
             rules='lishogi',occurrences=4,cap=1000,gpu='none',bootstrap=BOOT,resamples=50000,
             cpu=read(MODELS/'config.json')['cpu'],memory='OS available; no engine-specific limit')
    if (OUT/'config.json').is_file():
        saved=read(OUT/'config.json')
        if any(cfg[k]!=saved[k] for k in cfg) or len(saved['openings'])!=PAIRS+3:
            raise ValueError('changed frozen match protocol')
        return saved
    suite,skipped=openings()
    cfg.update(openings=suite,skipped=skipped)
    manifest(OUT,cfg)
    return cfg


def folder(pair):
    return RUN/'pairs'/f'{pair:04d}'


def players(row):
    a=row['first_arm']
    b='joint' if a=='value' else 'value'
    return [model(arm,row['fit_seed']) for arm in (a,b)]


def start(row,cpu,foreign,load):
    path=folder(row['pair'])
    path.mkdir(parents=True,exist_ok=True)
    if not (path/'dispatch.json').exists():
        save(path/'dispatch.json',dict(core=cpu,unix=time.time(),foreign_busy_cpus=foreign,core_load=load))
    if read(path/'dispatch.json')['core']!=cpu:
        raise ValueError('pair moved to a different core')
    a,b=players(row)
    args=[sys.executable,'research/match.py',path,'--a',a,'--b',b,'--cpu',cpu,'--pairs',1,
          '--seed',row['seed'],'--opening',len(row['moves']),'--ms',250,'--grace',40,'--qdepth',2,'--all-openings']
    for side in ('--opt-a','--opt-b'):
        for opt in OPTIONS:
            args.extend((side,opt))
    with (path/'worker.log').open('a') as log:
        return subprocess.Popen(list(map(str,args)),cwd=SNAP,stdout=log,stderr=subprocess.STDOUT)


def play(cfg):
    pending=[r for r in cfg['openings'] if not (folder(r['pair'])/'summary.json').exists()]
    active={}
    siblings={c:tuple(map(int,Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read_text().split(','))) for c in CORES}
    if len(set(siblings.values()))!=len(CORES) or not set(CORES)<=os.sched_getaffinity(0):
        raise ValueError('requested physical cores unavailable')
    freq=os.sysconf('SC_CLK_TCK')
    last,per=clocks.confirmation.ticks(),clocks.cpu_ticks()
    try:
        while pending or active:
            time.sleep(4)
            for c,p in list(active.items()):
                if p.poll() is not None:
                    if p.returncode:
                        raise RuntimeError(f'worker on CPU {c} exited {p.returncode}: {p.args}')
                    del active[c]
            now,current=clocks.confirmation.ticks(),clocks.cpu_ticks()
            span=(now[0]-last[0])*freq
            foreign=max(0.,(now[1]-last[1])/span)
            load={c:sum(current[t]-per[t] for t in siblings[c])/span for c in CORES}
            last,per=now,current
            limit=min(len(CORES), max(0, math.floor(15-foreign)))
            for c in sorted(CORES,key=load.get):
                if not pending or len(active)>=limit:
                    break
                if c in active or load[c]>.20:
                    continue
                for i,row in enumerate(pending):
                    receipt=folder(row['pair'])/'dispatch.json'
                    if not receipt.exists() or read(receipt)['core']==c:
                        active[c]=start(pending.pop(i),c,round(foreign,3),round(load[c],3))
                        break
    finally:
        # Each worker saves a game atomically. Let in-flight pairs finish on a recoverable scheduler error.
        for proc in active.values():
            proc.wait()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--status',action='store_true')
    a=p.parse_args()
    if a.status:
        print(len(list(RUN.glob('pairs/*/game-*.json'))),'/',2*(PAIRS+3),'games,',
              len(list(RUN.glob('pairs/*/summary.json'))),'/',PAIRS+3,'complete pairs')
        return
    os.chdir(ROOT)
    RUN.mkdir(exist_ok=True,parents=True)
    with (RUN/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=prepare()
        print('Frozen',len(cfg['openings']),'opening pairs, starting 250 ms games',flush=True)
        play(cfg)
        subprocess.run([sys.executable,str(Path(__file__).with_name('wide_objective_match_report642.py'))],
                       cwd=ROOT,check=True)


if __name__=='__main__':
    main()
