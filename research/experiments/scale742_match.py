"""Play the two preregistered 250-ms comparisons and independently replay every game."""
from collections import defaultdict
import fcntl
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

import scale742_fit as fit
from common import manifest, save, sha

data, prior, read = fit.data,fit.match,fit.read
CONTESTS={'corpus':(('full',3648),('small',3648)),
          'duration':(('full',14592),('full',3648))}


def register():
    schedule=prior.RESULTS/'config.json'
    cfg=read(schedule)
    if sha(schedule)!=read(prior.RESULTS/'summary.json')['protocol']:
        raise ValueError('Earlier opening schedule changed')
    manifest(data.OUT/'matches',dict(design=sha(data.DESIGN),driver=sha(__file__),
        schedule=sha(schedule),fit=sha(data.OUT/'fit/config.json'),contests={
        k:[list(arm) for arm in v] for k,v in CONTESTS.items()},movetime=250,
        pairs=len(cfg['openings']),grace_ms=cfg['grace_ms'],engine=cfg['files']['chushogi-ab'],
        scheduler=sha(prior.earlier.base.__file__),reporting=sha(sys.modules[prior.diagnostics.__module__].__file__)))


def freeze(contest,home,dest):
    previous=read(prior.RESULTS/'config.json')
    if (sha(prior.RESULTS/'config.json')!=read(prior.RESULTS/'summary.json')['protocol']
            or previous['scheduler']!=sha(prior.earlier.base.__file__)
            or previous['files']['research/paired_native_game.py']!=sha(prior.pair.__file__)):
        raise ValueError('Earlier game runner changed')
    files={}
    def copy(name,source,expected):
        path=home/name
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix(path.suffix+'.tmp')
            shutil.copy2(source,tmp)
            tmp.replace(path)
        if sha(path)!=expected:
            raise ValueError('Unexpected frozen runtime file '+name)
        files[name]=expected
    for name in ['chushogi-ab','chushogi-gen','az/eval_match.py','research/match.py','research/common.py',
                 'research/paired_native_game.py','research/budget_game642.py','tests/ab_replay.py']:
        copy(name,prior.SNAP/name,previous['files'][name])
    nets={}
    arms={}
    for side,(arm,step) in zip(('challenger','control'),CONTESTS[contest],strict=True):
        tag=f'{arm}-{step}'
        nets[tag]={}
        arms[side]=dict(model=tag,width=1024,kind='movetime',value=250)
        for seed in data.SEEDS:
            path=fit.directory(arm,seed)/f'step-{step}.nnue'
            record=read(data.OUT/'fit'/arm/str(seed)/f'step-{step}.json')
            if record['protocol']!=sha(data.OUT/'fit/config.json'):
                raise ValueError('Unregistered fit')
            name=f'{tag}-{seed}.nnue'
            copy(name,path,record['network'])
            nets[tag][str(seed)]=name
    cfg=dict(previous,**arms,driver=sha(__file__),fit=sha(data.OUT/'fit/config.json'),
             grading=sha(data.OUT/'grading.json'),schedule=sha(prior.RESULTS/'config.json'),
             files=files,networks=nets,engines={k:'chushogi-ab' for k in nets},contest=contest)
    manifest(dest,cfg)
    return cfg


def report(cfg,home,work,dest):
    digest=sha(dest/'config.json')
    if any(sha(home/n)!=h for n,h in cfg['files'].items()):
        raise ValueError('Snapshot changed')
    games=[]
    cells=defaultdict(list)
    for row in cfg['openings']:
        i=row['pair']
        folder=work/'pairs'/f'{i:04d}'
        core=read(folder/'dispatch.json')['core']
        if core not in cfg['cores'] or read(folder/'config.json')!=prior.pair.receipt(cfg,row,digest,core):
            raise ValueError('Mismatched opening or arm receipt')
        paths=[folder/f'game-{side}.json' for side in (0,1)]
        if read(folder/'summary.json')!=dict(pair=i,games=[sha(p) for p in paths]):
            raise ValueError('Changed paired game')
        for side,p in enumerate(paths):
            g=read(p)
            if (g['pair'],g['side_a'],g['moves'][:g['opening']])!=(i,side,row['moves']):
                raise ValueError('Mismatched opening or color')
            turns=g['trace']
            if (len(turns)!=len(g['moves'])-g['opening']+int(g['reason']=='resign')
                    or any(t['kind']!='movetime' or t['budget']!=250 for t in turns)):
                raise ValueError('Wrong search budget or missing decisions')
            games.append(dict(g,fit_seed=row['fit_seed'],opening_seed=row['seed'],cpu=core))
        cells[row['fit_seed'],row['first_challenger_side']].append(sum(g['score'] for g in games[-2:])/2)
    if len(games)!=144 or len(cells)!=6 or {len(x) for x in cells.values()}!={12}:
        raise ValueError('Incomplete match')
    stats=prior.tally(games)
    rng=np.random.default_rng(cfg['bootstrap'])
    estimates=np.mean([rng.choice(x,(cfg['resamples'],len(x))).mean(1) for _,x in sorted(cells.items())],axis=0)
    stats['paired95']=np.quantile(estimates,[.025,.975]).tolist()
    stats['by_seed']={s:prior.tally([g for g in games if g['fit_seed']==s]) for s in data.SEEDS}
    archive=dest/'games.json.gz'
    tmp=dest/'pending.gz'
    payload=dict(primary=dict(config=dict(pairs=72,side_a=cfg['challenger']['model'],protocol=digest),
                              games=games,summary=stats))
    tmp.write_bytes(gzip.compress(json.dumps(payload,separators=(',',':')).encode(),mtime=0))
    replay=subprocess.check_output([sys.executable,'tests/ab_replay.py',str(tmp)],cwd=home,text=True).strip()
    tmp.replace(archive)
    save(dest/'summary.json',dict(protocol=digest,archive=sha(archive),primary=stats,replay=replay,
                                  play=prior.diagnostics(cfg,games)))


def main():
    register()
    scheduler=prior.earlier.base
    with (data.RUN/'match.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for contest in CONTESTS:
            home=data.RUN/'match-snapshot'
            work=data.RUN/'matches'/contest
            dest=data.OUT/'matches'/contest
            cfg=freeze(contest,home,dest)
            scheduler.RUN,scheduler.SNAP,scheduler.OUT=work,home,dest
            scheduler.play(cfg)
            report(cfg,home,work,dest)
            print(contest,read(dest/'summary.json')['primary']['score'],flush=True)
        save(data.OUT/'complete.json',dict(grading=sha(data.OUT/'grading.json'),
             matches={n:sha(data.OUT/'matches'/n/'summary.json') for n in CONTESTS}))


if __name__=='__main__':
    if sys.argv[1:]==['--register']:
        register()
    elif len(sys.argv)==1:
        main()
    else:
        raise SystemExit('usage: scale742_match.py [--register]')
