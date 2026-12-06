"""Fixed 48-pair, 250 ms comparison of the first-seed distance and control exports."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np

import width_cap_match642 as prior
import sibling_train642 as task
from common import manifest, revision, save, sha
from teacher_match642 import freeze, load

ROOT = task.ROOT
FIT = ROOT/'research/results/lion-royal642'
OUT = FIT/'match'
RUN = ROOT/'research/runs/lion-royal642/match'
SNAP = RUN/'snapshot'
FIRST, PAIRS, BOOT = 1294200,48,1304200
CORES = list(range(4,16))
OPTIONS = ['Advance=2','PVS=false','FastQLeaf=false']


def setup():
    older = load(prior.OUT/'config.json')
    fit = load(FIT/'summary.json')
    files = {k:v for k,v in older['files'].items() if not k.endswith('.nnue')}
    files['chushogi-ab'] = load(FIT/'config.json')['binaries']['chushogi-ab']
    for name,digest in fit['full_models'].items():
        files[name+'.nnue'] = digest
    for name,digest in files.items():
        source = ROOT/name
        if name=='chushogi-ab':
            source = RUN.parent/'build'/name
        elif name.endswith('.nnue'):
            source = FIT/name
        dest = SNAP/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        freeze(source,dest,digest)
        dest.chmod(0o555 if name.startswith('chushogi-') else 0o444)
    suite = prior.opening_suite(FIRST,PAIRS)
    old_inputs = {task.input_key(r['sfen']) for r in older['openings']}
    if any(task.input_key(r['sfen']) in old_inputs for r in suite):
        raise ValueError('overlap with the previous width/cap match')
    return dict(pairs=PAIRS,first_seed=FIRST,openings=suite,files=files,driver=sha(__file__),
                opening_driver=sha(prior.__file__),revision=revision(),fit=sha(FIT/'summary.json'),seed=1234200,
                ms=250,grace_ms=40,threads=1,gpu='none',cores=CORES,options=OPTIONS,qdepth=2,rules='lishogi',
                occurrences=4,ply_cap=1000,early_stop=False,bootstrap_samples=50000,bootstrap_seed=BOOT)


def play(core):
    pairs = PAIRS//len(CORES)
    directory = RUN/f'cpu{core:02d}'
    directory.mkdir(exist_ok=True)
    cmd = [sys.executable,'research/match.py',directory,'--a','distance.nnue','--b','control.nnue',
           '--cpu',core,'--pairs',pairs,'--seed',FIRST+CORES.index(core)*pairs,'--all-openings','--opening',10,
           '--ms',250,'--grace',40,'--qdepth',2]
    for side in ['--opt-a','--opt-b']:
        for opt in OPTIONS:
            cmd.extend([side,opt])
    with (directory/'worker.log').open('a') as log:
        subprocess.run(list(map(str,cmd)),cwd=SNAP,stdout=log,stderr=subprocess.STDOUT,check=True)


def collect(cfg):
    games,blocks = [],[]
    for core in CORES:
        folder = RUN/f'cpu{core:02d}'
        block = load(folder/'config.json')
        expected = dict(a='distance.nnue',b='control.nnue',ms=250,grace=40,qdepth=2,threads=1,gpu='none',
                        occurrences=4,cap=1000,rules='lishogi',all_openings=True,opening=10,cpu=core,
                        seed=FIRST+len(games)//2,pairs=PAIRS//len(CORES),opt_a=OPTIONS,opt_b=OPTIONS)
        if any(block[k]!=v for k,v in expected.items()):
            raise ValueError('changed lane configuration')
        for name,digest in block['files'].items():
            if cfg['files'][str((SNAP/name).relative_to(SNAP))]!=digest:
                raise ValueError('worker file mismatch')
        blocks.append(block)
        for i in range(block['pairs']):
            pair = len(games)//2
            for side in (0,1):
                g = load(folder/f'game-{i:04d}-{side}.json')
                if (g['pair'],g['side_a'],g['opening'],g['moves'][:10])!=(i,side,10,cfg['openings'][pair]['moves']):
                    raise ValueError('wrong opening or colors')
                games.append(dict(g,pair=pair,cpu=core))
    scores = [g['score'] for g in games]
    paired = np.asarray(scores).reshape(PAIRS,2).mean(axis=1)
    rng = np.random.default_rng(BOOT)
    ci = np.quantile(rng.choice(paired,(50000,PAIRS)).mean(axis=1),[.025,.975]).tolist()
    report = dict(wins=scores.count(1),draws=scores.count(.5),losses=scores.count(0),score=float(paired.mean()),
                  games=len(games),pairs=PAIRS,paired_bootstrap95=ci,pair_scores=paired.tolist(),
                  reasons=dict(Counter(g['reason'] for g in games)))
    for side,name in [(True,'distance'),(False,'control')]:
        t = [t for g in games for ply,t in enumerate(g['trace'],g['opening']) if (ply%2==g['side_a'])==side]
        us = sum(i['us'] for i in t)
        report[name] = dict(median_depth=statistics.median(i['depth'] for i in t),decision_hours=us/3.6e9,
                            nps=sum(i['nodes'] for i in t)*1e6/us,
                            time_losses=sum(g['reason']=='time' and g['score']==int(not side) for g in games))
    pending = OUT/'pending-games.gz'
    task.pilot.archive(pending,{'250':dict(config=dict(pairs=PAIRS,blocks=blocks),games=games,summary=report)})
    subprocess.run([sys.executable,'tests/ab_replay.py',pending],cwd=SNAP,check=True)
    pending.replace(OUT/'games.json.gz')
    report['archive']=sha(OUT/'games.json.gz')
    save(OUT/'summary.json',report)
    print(report,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--status']:
        print(f'{len(list(RUN.glob("cpu*/game-*.json")))}/{2*PAIRS} games saved')
        sys.exit()
    os.chdir(ROOT)
    sibling_sets = {Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read_text() for c in CORES}
    if len(sibling_sets)!=len(CORES) or not set(CORES)<=os.sched_getaffinity(0):
        raise ValueError('expected independent physical cores 4–15')
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'match.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=setup()
        manifest(OUT,cfg)
        print('Frozen 48 openings and both exports',flush=True)
        with ThreadPoolExecutor(len(CORES)) as pool:
            list(pool.map(play,CORES))
        collect(cfg)
