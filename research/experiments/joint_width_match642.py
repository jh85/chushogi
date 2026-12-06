"""Run the registered equal-clock, matched-seed comparison of the two NNUE widths."""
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

import wide_objective_match642 as prior
from common import manifest, revision, save, sha
from match import INITIAL, Player, opening

ROOT, corpus, read = prior.ROOT, prior.corpus, prior.read
NAME='joint-width-match642'
OUT,RUN=ROOT/'research/results'/NAME,ROOT/'research/runs'/NAME
SNAP=RUN/'snapshot'
SEEDS,CORES,PAIRS=prior.SEEDS,prior.CORES,240
FIRST,BOOT=1704200,1714200
OPTIONS=dict(Threads=1,QDepth=2,Advance=2,RootGuardNodes=2000,PVS='false',FastQLeaf='false')


def freeze():
    training=corpus.OUT
    grading=read(ROOT/'research/results/independent-width642/grading/config.json')
    protocol=sha(training/'fit/config.json')
    if read(training/'summary.json')['config']!=protocol or read(training/'fit/config.json')['ranking_weight']!=.1:
        raise ValueError('training recipe or summary mismatch')
    files={n:ROOT/n for n in ('research/common.py','research/match.py','az/eval_match.py','tests/ab_replay.py','chushogi-gen','Makefile')}
    files['research/paired_native_game.py']=Path(__file__).with_name('paired_native_game.py')
    files.update({str(p.relative_to(ROOT)):p for p in (ROOT/'src').rglob('*') if p.suffix in ('.h','.cpp')})
    engines,networks={},{}
    for width,build in [(16,ROOT),(1024,prior.BUILD)]:
        w=str(width)
        engines[w]=f'chushogi-ab-{w}'
        files[engines[w]]=build/'chushogi-ab'
        if sha(files[engines[w]])!=grading['binaries'][w]['chushogi-ab']:
            raise ValueError('changed graded native build')
        networks[w]={}
        for seed in SEEDS:
            tag=f'w{width}-s{seed}'
            rec=read(training/tag/'epoch-32.json')
            name=tag+'.nnue'
            source=corpus.RUN/'epoch-32'/name
            digest=sha(source)
            if (rec['protocol'],rec['width'],rec['seed'],rec['epoch'],rec['network'])!=(protocol,width,seed,32,digest):
                raise ValueError(f'changed epoch-32 export {name}')
            if width==1024 and digest!=read(prior.MODELS/'joint'/tag/'epoch-32.json')['network']:
                raise ValueError('wide export differs from the previous joint control')
            files[name]=source
            networks[w][str(seed)]=name
    if sha(files['chushogi-gen'])!=read(corpus.OUT/'config.json')['source']['referee']:
        raise ValueError('referee mismatch')
    digests={}
    for name,source in files.items():
        dst=SNAP/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():
            tmp=dst.with_suffix(dst.suffix+'.tmp')
            shutil.copy2(source,tmp)
            tmp.chmod(tmp.stat().st_mode & ~0o222)
            tmp.replace(dst)
        digests[name]=sha(source)
        if digests[name]!=sha(dst):
            raise ValueError('changed snapshot: '+name)
    return engines,networks,digests


def suite():
    rows,skipped=[],[]
    with closing(Player(str(SNAP/'chushogi-gen'),'')) as ref:
        ref.cmd('rules lishogi','ok')
        blocked,seeds=corpus.exclusions(ref)
        for r in read(prior.OUT/'config.json')['openings']:
            seeds.add(r['seed'])
            blocked.add(corpus.key(r['sfen']))
        for r in corpus.sibling.read_archive(corpus.OUT/'labels.json.gz'):
            seeds.add(r['seed'])
            blocked.update(corpus.key(x['sfen']) for x in (r,*r['children']))
        for p in sorted((corpus.SOURCE/'games').glob('*.json')):
            g=read(p)
            seeds.add(g['seed'])
            ref.cmd('position sfen '+INITIAL+' moves '+' '.join(g['moves'][:10]),'ok')
            blocked.add(corpus.key(ref.cmd('sfen','sfen')))
        seed=FIRST
        while len(rows)<PAIRS:
            moves,_=opening(ref,10,seed)
            sfen=ref.cmd('sfen','sfen')
            key=corpus.key(sfen)
            if seed in seeds or key in blocked:
                skipped.append(seed)
            else:
                i=len(rows)
                rows.append(dict(pair=i,seed=seed,sfen=sfen,moves=moves,fit_seed=SEEDS[i%len(SEEDS)],
                                 first_narrow_side=(i//len(SEEDS))%2))
                seeds.add(seed)
                blocked.add(key)
            seed+=1
    return rows,skipped


def prepare():
    engines,networks,files=freeze()
    cfg=dict(driver=sha(__file__),design=sha(Path(__file__).with_name(NAME+'.md')),revision=revision(),
             fit=sha(corpus.OUT/'fit/config.json'),prior_match=sha(prior.OUT/'config.json'),files=files,
             engines=engines,networks=networks,widths=[16,1024],training_seeds=list(SEEDS),pairs=PAIRS,
             cores=CORES,cpu=read(corpus.OUT/'fit/config.json')['cpu'],gpu='none',memory='OS available',
             threads=1,ms=250,grace_ms=40,rules='lishogi',options=OPTIONS,cap=1000,occurrences=4,
             bootstrap=BOOT,resamples=50000,opening_seed=FIRST)
    if (OUT/'config.json').exists():
        old=read(OUT/'config.json')
        if any(old[k]!=v for k,v in cfg.items()) or len(old['openings'])!=PAIRS:
            raise ValueError('changed existing match protocol')
        return old
    rows,skipped=suite()
    cfg.update(openings=rows,skipped=skipped)
    manifest(OUT,cfg)
    return cfg


def folder(i):
    return RUN/'pairs'/f'{i:04d}'


def play(cfg):
    pending=[r for r in cfg['openings'] if not (folder(r['pair'])/'summary.json').exists()]
    siblings={c:tuple(map(int,Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read_text().split(','))) for c in CORES}
    if not set(CORES)<=os.sched_getaffinity(0) or len(set(siblings.values()))!=len(CORES):
        raise ValueError('physical core allocation unavailable')
    hz=os.sysconf('SC_CLK_TCK')
    last,per=prior.clocks.confirmation.ticks(),prior.clocks.cpu_ticks()
    active={}
    try:
        while active or pending:
            time.sleep(4)
            for c,p in list(active.items()):
                if p.poll() is not None:
                    if p.returncode:
                        raise RuntimeError(f'pair process failed: {p.args}')
                    del active[c]
            now,current=prior.clocks.confirmation.ticks(),prior.clocks.cpu_ticks()
            span=(now[0]-last[0])*hz
            foreign=max(0.,(now[1]-last[1])/span)
            load={c:sum(current[t]-per[t] for t in siblings[c])/span for c in CORES}
            last,per=now,current
            for c in sorted(CORES,key=load.get):
                if not pending or len(active)>=max(0,math.floor(15-foreign)):
                    break
                if c in active or load[c]>.20:
                    continue
                for i,row in enumerate(pending):
                    d=folder(row['pair'])
                    receipt=d/'dispatch.json'
                    if receipt.exists() and read(receipt)['core']!=c:
                        continue
                    d.mkdir(parents=True,exist_ok=True)
                    if not receipt.exists():
                        save(receipt,dict(core=c,unix=time.time(),foreign_busy_cpus=round(foreign,3),core_load=round(load[c],3)))
                    args=[sys.executable,'research/paired_native_game.py',str(OUT/'config.json'),str(d),str(row['pair']),str(c)]
                    with (d/'worker.log').open('a') as log:
                        active[c]=subprocess.Popen(args,cwd=SNAP,stdout=log,stderr=subprocess.STDOUT)
                    pending.pop(i)
                    break
    finally:
        for p in active.values():
            p.wait()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--status',action='store_true')
    args=p.parse_args()
    if args.status:
        print(len(list(RUN.glob('pairs/*/game-*.json'))),'/',2*PAIRS,'games;',
              len(list(RUN.glob('pairs/*/summary.json'))),'/',PAIRS,'complete pairs')
        return
    os.chdir(ROOT)
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=prepare()
        print('Frozen',len(cfg['openings']),'openings; starting paired match',flush=True)
        play(cfg)
        subprocess.run([sys.executable,str(Path(__file__).with_name('joint_width_match_report642.py'))],cwd=ROOT,check=True)


if __name__=='__main__':
    main()
