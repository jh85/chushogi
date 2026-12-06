"""Frozen on/off playing pilot of the three-ply guard, with the same signed-16 model."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import fcntl
import os
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np
import screened_defenses642 as study
from common import manifest, revision, save, sha
from match import Player, opening
from teacher_match642 import freeze

ROOT, pilot = study.ROOT, study.pilot
OUT = ROOT/'research/results/root-guard642'
RUN = ROOT/'research/runs/root-guard642'
SNAP = RUN/'snapshot'
CORES = tuple(range(4,16))
FIRST, PAIRS, BOOT = 1454200,24,1464200
OPTIONS = ['Advance=2','PVS=false','FastQLeaf=false']
MODEL = 'prior-signed.nnue'
BUDGET = 2000


def setup():
    prior = study.OUT/'match/config.json'
    prior_files = pilot.load(prior)['files']
    model = study.prev.OUT/'models/new_control-1234200.nnue'
    if sha(model)!=prior_files[MODEL]: raise ValueError('changed export')
    files = {k:sha(ROOT/k) for k in ('research/match.py','research/common.py','az/eval_match.py',
             'tests/ab_replay.py','Makefile','chushogi-ab','chushogi-gen')}
    files[MODEL] = sha(model)
    for name,digest in files.items():
        dest = SNAP/name
        dest.parent.mkdir(exist_ok=True,parents=True)
        freeze(model if name==MODEL else ROOT/name,dest,digest)
        dest.chmod(0o555 if name.startswith('chushogi-') else 0o444)
    suite = []
    with closing(Player(str(SNAP/'chushogi-gen'),'')) as ref:
        ref.cmd('rules lishogi','ok')
        used = set()
        if not (OUT/'config.json').exists():
            used = study.prev.protected(ref)
            for path in (study.prev.OUT,study.old.OUT,study.OUT):
                for r in study.task.read_archive(path/'plan.json.gz'):
                    used.update(study.task.input_key(c['sfen']) for c in [r,*r['children']])
                    ref.cmd('position sfen '+pilot.INITIAL+' moves '+' '.join(r['moves'][:10]),'ok')
                    used.add(study.task.input_key(ref.cmd('sfen','sfen')))
        for i in range(PAIRS):
            moves,_=opening(ref,10,FIRST+i)
            sfen=ref.cmd('sfen','sfen')
            key=study.task.input_key(sfen)
            if key in used: raise ValueError('duplicate opening')
            used.add(key)
            suite.append(dict(seed=FIRST+i,moves=moves,sfen=sfen))
    cfg=dict(revision=revision(),driver=sha(__file__),files=files,
        sources={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'src').rglob('*')) if p.suffix in ('.cpp','.h')},
        openings=suite,guard_a=BUDGET,guard_b=0,ms=250,grace_ms=40,cores=list(CORES),threads=1,gpu='none',
        rules='lishogi',repetition=4,ply_cap=1000,options=OPTIONS,qdepth=2,early_stop=False,opening_seed=FIRST,
        pairs=PAIRS,bootstrap_seed=BOOT,resamples=50000,model_sha256=sha(model),
        endpoint='A wins plus half draws, 95% percentile bootstrap of whole reversed-color pairs')
    manifest(OUT,cfg)
    return cfg


def play(core):
    n=PAIRS//len(CORES)
    lane=RUN/f'cpu{core:02d}'
    lane.mkdir(exist_ok=True)
    args=[sys.executable,'research/match.py',lane,'--a',MODEL,'--b',MODEL,'--cpu',core,'--pairs',n,
          '--seed',FIRST+CORES.index(core)*n,'--ms',250,'--grace',40,'--qdepth',2,'--all-openings','--opening',10]
    for side,budget in (('--opt-a',BUDGET),('--opt-b',0)):
        for opt in [*OPTIONS,f'RootGuardNodes={budget}']: args.extend((side,opt))
    with (lane/'worker.log').open('a') as log:
        subprocess.run(list(map(str,args)),cwd=SNAP,stdout=log,stderr=subprocess.STDOUT,check=True)


def collect(cfg):
    games,blocks=[],[]
    for core in CORES:
        lane=RUN/f'cpu{core:02d}'
        block=pilot.load(lane/'config.json')
        assert block['opt_a']==OPTIONS+[f'RootGuardNodes={BUDGET}'] and block['opt_b']==OPTIONS+['RootGuardNodes=0']
        assert block['a']==block['b']==MODEL and block['ms']==250 and block['cpu']==core
        assert all(cfg['files'][str((SNAP/k).relative_to(SNAP))]==v for k,v in block['files'].items())
        blocks.append(block)
        for i in range(PAIRS//len(CORES)):
            pair=len(games)//2
            for side in (0,1):
                g=pilot.load(lane/f'game-{i:04d}-{side}.json')
                assert (g['pair'],g['side_a'],g['moves'][:10])==(i,side,cfg['openings'][pair]['moves'])
                games.append(dict(g,pair=pair,cpu=core))
    scores=[g['score'] for g in games]
    pairs=np.array(scores).reshape(PAIRS,2).mean(axis=1)
    draws=np.random.default_rng(BOOT).choice(pairs,(50000,PAIRS)).mean(axis=1)
    report=dict(games=len(games),pairs=PAIRS,wins=scores.count(1),losses=scores.count(0),draws=scores.count(.5),
        score=float(pairs.mean()),paired95=np.quantile(draws,[.025,.975]).tolist(),pair_scores=pairs.tolist(),
        reasons=dict(Counter(g['reason'] for g in games)))
    for on in (True,False):
        t=[m for g in games for i,m in enumerate(g['trace'],g['opening']) if (i%2==g['side_a'])==on]
        us=sum(m['us'] for m in t)
        info=dict(decisions=len(t),decision_seconds=us/1e6,median_depth=statistics.median(m['depth'] for m in t),
                  nodes_per_second=sum(m['nodes'] for m in t)*1e6/us,
                  time_losses=sum(g['reason']=='time' and g['score']==int(not on) for g in games))
        if on:
            for k in ('guardprobes','guardus','guardunknown','guardnodes','guardrejected'):
                info[k]=sum(m[k] for m in t)
            info['moves_with_a_proof']=sum(m['guardrejected']>0 for m in t)
        report['on' if on else 'off']=info
    pending=OUT/'pending-games.gz'
    pilot.archive(pending,{'250':dict(config=dict(pairs=PAIRS,blocks=blocks),games=games,summary=report)})
    subprocess.run([sys.executable,'tests/ab_replay.py',pending],cwd=SNAP,check=True)
    pending.replace(OUT/'games.json.gz')
    save(OUT/'summary.json',dict(report,archive=sha(OUT/'games.json.gz'),protocol=sha(OUT/'config.json')))
    print(report,flush=True)


if __name__=='__main__':
    os.chdir(ROOT)
    if sys.argv[1:]==['--status']:
        print(f'{len(list(RUN.glob("cpu*/game-*.json")))}/{PAIRS*2} games')
        sys.exit()
    if sys.argv[1:] or PAIRS%len(CORES) or not set(CORES)<=os.sched_getaffinity(0): raise ValueError('invalid invocation')
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'match.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=setup()
        with ThreadPoolExecutor(len(CORES)) as workers: list(workers.map(play,CORES))
        collect(cfg)
