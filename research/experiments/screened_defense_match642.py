"""Play and replay the fixed 250 ms match between the screened-256 and prior signed exports."""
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

ROOT, pilot, task = study.ROOT, study.pilot, study.task
RUN, OUT = study.RUN/'match', study.OUT/'match'
SNAP = RUN/'snapshot'
SEED, FIRST, BOOT = 1234200, 1434200, 1444200
PAIRS, CORES = 96, tuple(range(4,16))
MS, GRACE, DEPTH = 250, 40, 2
OPTIONS = ['Advance=2','PVS=false','FastQLeaf=false']
A, B = 'screened-256.nnue','prior-signed.nnue'


def snapshot():
    reference=pilot.load(ROOT/'research/results/lion-royal642/match/config.json')['files']
    models=pilot.load(study.OUT/'results.json')['models']
    files={k:v for k,v in reference.items() if not k.endswith('.nnue')}
    files.update({A:models[f'shallow-{SEED}'], B:models[f'prior-{SEED}']})
    sources={A:study.OUT/'models'/f'shallow-{SEED}.nnue',
             B:study.prev.OUT/'models'/f'new_control-{SEED}.nnue',
             'chushogi-ab':ROOT/'research/runs/lion-royal642/build/chushogi-ab'}
    for name,h in files.items():
        dest=SNAP/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        freeze(sources.get(name,ROOT/name),dest,h)
        dest.chmod(0o555 if name.startswith('chushogi-') else 0o444)
    return files


def suite():
    with closing(Player(str(SNAP/'chushogi-gen'),'')) as ref:
        ref.cmd('rules lishogi','ok')
        used=set()
        if not (OUT/'config.json').exists():
            used=study.prev.protected(ref)
            for archive in (study.prev.OUT,study.old.OUT,study.OUT):
                for r in task.read_archive(archive/'plan.json.gz'):
                    used.update(task.input_key(c['sfen']) for c in [r,*r['children']])
                    used.update(task.input_key(r[k]) for k in ('before','after') if k in r)
                    ref.cmd('position sfen '+pilot.INITIAL+' moves '+' '.join(r['moves'][:10]),'ok')
                    used.add(task.input_key(ref.cmd('sfen','sfen')))
            # Include opening positions from complete unselected source games as well.
            for source in [study.prev.SOURCE,study.old.TRAJ,study.TRAJ]:
                paths=list(source.glob('*.tsv'))
                if len(paths)!=pilot.load(source/'config.json')['games']: raise ValueError('incomplete source games')
                for path in paths:
                    with path.open() as f: used.add(task.input_key(f.readline().split('\t')[0]))
        rows=[]
        for i in range(PAIRS):
            moves,_=opening(ref,10,FIRST+i)
            pos=ref.cmd('sfen','sfen')
            key=task.input_key(pos)
            if key in used: raise ValueError(f'duplicate effective opening at seed {FIRST+i}')
            used.add(key)
            rows.append(dict(pair=i,seed=FIRST+i,moves=moves,sfen=pos))
        return rows


def play(core):
    count=PAIRS//len(CORES)
    lane=RUN/f'cpu{core:02d}'
    lane.mkdir(exist_ok=True)
    cmd=[sys.executable,'research/match.py',lane,'--a',A,'--b',B,'--cpu',core,
         '--seed',FIRST+CORES.index(core)*count,'--pairs',count,'--all-openings','--opening',10,
         '--ms',MS,'--grace',GRACE,'--qdepth',DEPTH]
    for side in ('--opt-a','--opt-b'):
        for opt in OPTIONS: cmd.extend([side,opt])
    with (lane/'worker.log').open('a') as log:
        subprocess.run(list(map(str,cmd)),cwd=SNAP,stdout=log,stderr=subprocess.STDOUT,check=True)


def wdl(games):
    scores=[g['score'] for g in games]
    return dict(wins=scores.count(1),draws=scores.count(.5),losses=scores.count(0),score=statistics.mean(scores))


def collect(cfg):
    games,blocks=[],[]
    count=PAIRS//len(CORES)
    for i,core in enumerate(CORES):
        lane=RUN/f'cpu{core:02d}'
        block=pilot.load(lane/'config.json')
        expected=dict(a=A,b=B,ms=MS,grace=GRACE,qdepth=DEPTH,threads=1,gpu='none',rules='lishogi',
            seed=FIRST+i*count,pairs=count,cpu=core,opening=10,all_openings=True,occurrences=4,cap=1000,
            opt_a=OPTIONS,opt_b=OPTIONS)
        if any(block[k]!=v for k,v in expected.items()): raise ValueError('lane settings differ')
        if any(cfg['files'][str((SNAP/k).relative_to(SNAP))]!=v for k,v in block['files'].items()):
            raise ValueError('lane binary or model differs')
        blocks.append(block)
        for j in range(count):
            pair=i*count+j
            for side in (0,1):
                g=pilot.load(lane/f'game-{j:04d}-{side}.json')
                if (g['pair'],g['side_a'],g['opening'],g['moves'][:10])!=(j,side,10,cfg['openings'][pair]['moves']):
                    raise ValueError('wrong pair assignment or moves')
                games.append(dict(g,pair=pair,cpu=core))
    ps=np.array([g['score'] for g in games]).reshape(PAIRS,2).mean(axis=1)
    rng=np.random.default_rng(BOOT)
    intervals=np.quantile(rng.choice(ps,(50000,PAIRS)).mean(axis=1),[.025,.975]).tolist()
    report=dict(**wdl(games),games=len(games),pairs=PAIRS,pair_scores=ps.tolist(),paired_bootstrap95=intervals,
        reasons=dict(Counter(g['reason'] for g in games)),by_color={c:wdl(games[s::2]) for s,c in enumerate(('sente','gote'))},
        pair_wins=int((ps>.5).sum()),pair_ties=int((ps==.5).sum()),pair_losses=int((ps<.5).sum()))
    for is_a,name in [(True,'screened_256'),(False,'prior_signed')]:
        t=[t for g in games for ply,t in enumerate(g['trace'],g['opening']) if (ply%2==g['side_a'])==is_a]
        us=sum(i['us'] for i in t)
        report[name]=dict(decisions=len(t),decision_hours=us/3.6e9,median_depth=statistics.median(i['depth'] for i in t),
            nps=sum(i['nodes'] for i in t)*1e6/us,time_losses=sum(g['reason']=='time' and g['score']==int(not is_a) for g in games))
    staging=OUT/'pending-games.gz'
    pilot.archive(staging,{'250':dict(config=dict(pairs=PAIRS,blocks=blocks),games=games,summary=report)})
    subprocess.run([sys.executable,'tests/ab_replay.py',staging],cwd=SNAP,check=True)
    staging.replace(OUT/'games.json.gz')
    save(OUT/'summary.json',dict(report,archive=sha(OUT/'games.json.gz'),protocol=sha(OUT/'config.json')))
    print('Screened 256',wdl(games),'paired 95%',intervals,flush=True)


def run():
    os.chdir(ROOT)
    if sys.argv[1:]==['--status']:
        print(f'{len(list(RUN.glob("cpu*/game-*.json")))}/{2*PAIRS} games saved')
        return
    if sys.argv[1:]: raise ValueError('unexpected arguments')
    if PAIRS%len(CORES) or not set(CORES)<=os.sched_getaffinity(0) or len({
        Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read_text() for c in CORES})!=len(CORES):
        raise ValueError('match expects 12 distinct physical cores')
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'match.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=dict(files=snapshot(),openings=suite(),revision=revision(),driver=sha(__file__),
            training_result=sha(study.OUT/'results.json'),training_seed=SEED,first_opening_seed=FIRST,
            pairs=PAIRS,ms=MS,grace_ms=GRACE,qdepth=DEPTH,options=OPTIONS,cores=list(CORES),threads=1,gpu='none',
            ram='OS available, no engine-specific limit',rules='lishogi',occurrences=4,ply_cap=1000,
            early_stop=False,bootstrap_seed=BOOT,bootstrap_samples=50000,
            primary='screened-256 win plus half draw score, 95% percentile bootstrap over complete opening pairs',
            decision='favor an arm only if its paired interval excludes 50 percent',
            termination='board terminal, fourfold repetition or ply cap draw, engine resignation, timeout loses')
        manifest(OUT,cfg)
        print(f'Frozen {PAIRS} openings, training seed {SEED}, 250 ms per move.',flush=True)
        with ThreadPoolExecutor(len(CORES)) as workers: list(workers.map(play,CORES))
        collect(cfg)


if __name__=='__main__':
    run()
