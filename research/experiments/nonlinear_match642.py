"""Build, verify, play and replay the registered 1,024-channel nonlinear-head trial."""
import argparse
from collections import Counter
import fcntl
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import nonlinear_fit642 as fit
import nonlinear_pair642 as pair
import search_budget642 as earlier
from common import manifest, save, sha
from search_budget_report642 import diagnostics
from wide_objective_match_report642 import tally

ROOT,RUN,OUT,read=fit.ROOT,fit.RUN,fit.OUT,fit.read
SNAP=RUN/'snapshot'
RESULTS=OUT/'match'
FLAGS='-O2 -std=c++17 -Wall -Wextra -DCHU_NNUE_WIDE_WIDTH=1024'


def freeze_file(name, source):
    dest=SNAP/name
    dest.parent.mkdir(parents=True,exist_ok=True)
    digest=sha(source)
    if not dest.exists():
        tmp=dest.with_suffix(dest.suffix+'.tmp')
        shutil.copy2(source,tmp)
        tmp.replace(dest)
    if sha(dest)!=digest:
        raise ValueError('Snapshot mismatch: '+name)
    return digest


def build():
    names=['Makefile','tests/ab_test.cpp','tests/perft_cases.tsv']
    names.extend(str(p.relative_to(ROOT)) for p in sorted((ROOT/'src').rglob('*')) if p.suffix in ('.cpp','.h'))
    files={n:freeze_file(n,ROOT/n) for n in names}
    subprocess.run(['make','-s','-j2','CXX=g++','CXXFLAGS='+FLAGS,'chushogi-ab','ab-tests'],cwd=SNAP,check=True)
    return dict(files,**{n:sha(SNAP/n) for n in ('chushogi-ab','ab-tests')})


def freeze():
    prior=earlier.OUT/'equal-nodes/config.json'
    old=read(prior)
    if old['scheduler']!=sha(earlier.base.__file__) or fit.protocol()!=read(OUT/'config.json'):
        raise ValueError('Earlier protocol differs')
    files=build()
    for n in ['chushogi-gen','research/common.py','research/match.py','az/eval_match.py','tests/ab_replay.py']:
        files[n]=freeze_file(n,earlier.SNAP/n)
        if files[n]!=old['files'][n]:
            raise ValueError('Changed match or referee dependency')
    files['research/budget_game642.py']=freeze_file('research/budget_game642.py',earlier.SNAP/earlier.WORKER)
    if files['research/budget_game642.py']!=old['files'][earlier.WORKER]:
        raise ValueError('Changed game runner')
    files[earlier.WORKER]=freeze_file(earlier.WORKER,Path(pair.__file__))
    nets={arm:{} for arm in ('nonlinear','linear')}
    for seed in fit.SEEDS:
        tag=fit.train.name(1024,seed)
        for arm,folder,rec in [('nonlinear',RUN,read(OUT/(tag+'.json'))),
                ('linear',fit.audit.STAGE,read(fit.audit.OUT/('rescaled-'+tag+'.json')))]:
            name=arm+'-'+str(seed)+'.nnue'
            nets[arm][str(seed)]=name
            files[name]=freeze_file(name,folder/(tag+'.nnue'))
            if files[name]!=rec['network']:
                raise ValueError('Wrong export '+name)
    keys=('pairs','openings','cores','gpu','memory','cpu','rules','options','cap','occurrences',
          'grace_ms','watchdog_s','training_seeds','threads')
    cfg={k:old[k] for k in keys}
    cfg.update(driver=sha(__file__),fit=sha(OUT/'config.json'),schedule=sha(prior),compiler=subprocess.check_output(
        ['g++','--version'],text=True).splitlines()[0],flags=FLAGS,files=files,
        scheduler=sha(earlier.base.__file__),networks=nets,engines={a:'chushogi-ab' for a in nets},
        challenger=dict(model='nonlinear',width=1024,kind='nodes',value=170000),
        control=dict(model='linear',width=1024,kind='nodes',value=170000),bootstrap=1794200,resamples=50000)
    manifest(RESULTS,cfg)
    return cfg


def natives(net, rows):
    old=Path.cwd()
    try:
        os.chdir(SNAP)
        return fit.train.control.cpp_scores(net,rows)
    finally:
        os.chdir(old)


def malformed(path):
    raw=path.read_bytes()
    # Wrong mixer scale, truncated weights, trailing payload and a dot product
    # whose worst-case int32 accumulator could overflow.
    cases=[raw[:20]+b'\0\0'+raw[22:],raw[:-1],raw+b'\0']
    bad=bytearray(raw)
    start=len(fit.HEADER)+fit.ROWS*fit.WIDTH*2+2
    bad[start:start+2*(fit.WIDTH-1)]=b'\xff\x7f'*(fit.WIDTH-1)
    cases.append(bad)
    with TemporaryDirectory() as d:
        for i,data in enumerate(cases):
            p=Path(d)/f'bad-{i}.nnue'
            p.write_bytes(data)
            output=subprocess.check_output([str(SNAP/'chushogi-ab')],input=f'setoption name EvalFile value {p}\nquit\n',text=True)
            if 'info string error' not in output:
                raise ValueError(f'Malformed network accepted: {i}')


def grade(cfg):
    study,recipe,_,_,_,val,_,rows=fit.fit.prepare()
    if study!=read(fit.fit.OUT/'fit/config.json'):
        raise ValueError('Changed development inputs')
    by={arm:[] for arm in cfg['networks']}
    checks={}
    for seed in fit.SEEDS:
        tag=fit.train.name(1024,seed)
        for arm in by:
            net=SNAP/cfg['networks'][arm][str(seed)]
            cp=natives(net,rows)
            ids=val[0].numpy()
            ref=(fit.integer_scores(net,ids)[0] if arm=='nonlinear' else fit.audit.grade.integer_scores(net,1024,ids))
            if not np.array_equal(cp,ref):
                raise ValueError(f'Integer parity mismatch: {arm}, {seed}')
            groups=fit.audit.grade.static_metrics(rows,cp,recipe['temperature_cp'])
            rec=read(OUT/(tag+'.json') if arm=='nonlinear' else fit.audit.OUT/('rescaled-'+tag+'.json'))
            if groups!=rec['by_game']:
                raise ValueError('Validation receipt differs')
            by[arm].append(groups)
            checks[net.name]=subprocess.check_output([str(SNAP/'ab-tests'),str(net)],cwd=SNAP,text=True).strip()
    malformed(SNAP/cfg['networks']['nonlinear'][str(fit.SEEDS[0])])
    keys=sorted(by['linear'][0],key=int)
    metrics={}
    arr={}
    for arm,obs in by.items():
        arr[arm]=np.mean([[g[k] for k in keys] for g in obs],axis=0)
        t=arr[arm].sum(0)
        metrics[arm]=dict(ordering=t[0]/t[1],mae_pp=100*t[2]/t[3])
    a,b=arr['nonlinear'],arr['linear']
    if not np.array_equal(a[:,[1,3]],b[:,[1,3]]) or len(keys)!=204:
        raise ValueError('Unpaired validation games')
    den=a[:,[1,3]]
    diff=100*(a-b)[:,[0,2]]
    ix=np.random.default_rng(1784200).integers(len(a),size=(10000,len(a)))
    ci=np.quantile(diff[ix].sum(1)/den[ix].sum(1),[.025,.975],axis=0)
    save(OUT/'grading.json',dict(protocol=sha(RESULTS/'config.json'),metrics=metrics,checks=checks,
          native_children=1230,malformed_rejected=4,changes={k:[diff[:,i].sum()/den[:,i].sum(),*ci[:,i]]
          for i,k in enumerate(('ordering_pp','mae_pp'))}))


def report(cfg):
    protocol=sha(RESULTS/'config.json')
    games,starts=[],[]
    strata={}
    if any(sha(SNAP/n)!=h for n,h in cfg['files'].items()):
        raise ValueError('Snapshot changed after play')
    for row in cfg['openings']:
        i=row['pair']
        d=RUN/'match/pairs'/f'{i:04d}'
        disp=read(d/'dispatch.json')
        if (disp['core'] not in cfg['cores'] or read(d/'config.json')!=pair.receipt(cfg,row,protocol,disp['core'])):
            raise ValueError(f'Wrong worker at pair {i}')
        starts.append(disp['unix'])
        paths=[d/f'game-{c}.json' for c in (0,1)]
        if read(d/'summary.json')!=dict(pair=i,games=[sha(p) for p in paths]):
            raise ValueError('Worker digest mismatch')
        for c,p in enumerate(paths):
            g=read(p)
            if (g['pair'],g['side_a'],g['moves'][:g['opening']])!=(i,c,row['moves']) or g['reason']=='time':
                raise ValueError('Color, opening or watchdog mismatch')
            if len(g['trace'])!=len(g['moves'])-g['opening']+int(g['reason']=='resign'):
                raise ValueError('Incomplete trace')
            if any(t['kind']!='nodes' or t['budget']!=170000 or not 0<=t['nodes']<=170000 for t in g['trace']):
                raise ValueError('Wrong search allocation')
            games.append(dict(g,source_pair=row['source_pair'],opening_seed=row['seed'],fit_seed=row['fit_seed'],cpu=disp['core']))
        strata.setdefault((row['fit_seed'],row['first_challenger_side']),[]).append(sum(g['score'] for g in games[-2:])/2)
    if len(strata)!=6 or {len(s) for s in strata.values()}!={12} or len(games)!=144:
        raise ValueError('Incomplete matched sample')
    result=tally(games)
    rng=np.random.default_rng(cfg['bootstrap'])
    scores=np.mean([rng.choice(s,(cfg['resamples'],len(s))).mean(1) for _,s in sorted(strata.items())],axis=0)
    result['paired95']=np.quantile(scores,[.025,.975]).tolist()
    result['by_seed']={s:tally([g for g in games if g['fit_seed']==s]) for s in fit.SEEDS}
    tmp=RESULTS/'pending.gz'
    with tmp.open('wb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as stream:
        stream.write(json.dumps(dict(primary=dict(config=dict(pairs=72,side_a='nonlinear',protocol=protocol),
                     games=games,summary=result)),separators=(',',':')).encode())
    replay=subprocess.check_output([sys.executable,'tests/ab_replay.py',str(tmp)],cwd=SNAP,text=True)
    archive=RESULTS/'games.json.gz'
    tmp.replace(archive)
    end=max(p.stat().st_mtime for p in (RUN/'match/pairs').glob('*/game-*.json'))
    save(RESULTS/'summary.json',dict(protocol=protocol,archive=sha(archive),primary=result,replay=replay.strip(),
         play=diagnostics(cfg,games),elapsed_seconds=end-min(starts)))
    print(replay.strip(),result['score'],result['paired95'],flush=True)


def status():
    for s in fit.SEEDS:
        log=RUN/f'{s}.log'
        print(s,log.read_text().splitlines()[-1:] if log.exists() else [])
    print(len(list((RUN/'match/pairs').glob('*/game-*.json'))),'/ 144 games; verified =',
          (RESULTS/'summary.json').exists())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--status',action='store_true')
    if p.parse_args().status:
        status()
        return
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'match.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=freeze()
        grade(cfg)
        print('Native parity and tests passed. Playing 72 opening pairs.',flush=True)
        base=earlier.base
        old=base.RUN,base.OUT,base.SNAP
        try:
            base.RUN,base.OUT,base.SNAP=RUN/'match',RESULTS,SNAP
            base.play(cfg)
        finally:
            base.RUN,base.OUT,base.SNAP=old
        report(cfg)


if __name__=='__main__':
    main()
