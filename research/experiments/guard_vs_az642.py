"""Equal-clock matches between the frozen guarded signed-16 player and full AlphaZero 642."""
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
import root_guard642 as guard
import sibling_vs_az642 as az
from common import manifest, revision, save, sha
from match import Player, opening
from teacher_match642 import freeze, load

ROOT, study = guard.ROOT, guard.study
RUN = ROOT/'research/runs/guard-vs-az642'
OUT = ROOT/'research/results/guard-vs-az642'
SNAP = RUN/'snapshot'
CELLS = {250:36, 1000:24}
FIRST, BOOT = 1474200,1484200
OPTIONS = [*guard.OPTIONS,f'RootGuardNodes={guard.BUDGET}']


def freeze_files():
    guard_cfg, az_cfg = load(guard.OUT/'config.json'),load(az.OUT/'config.json')
    files = dict(guard_cfg['files'])
    if files[guard.MODEL]!=guard_cfg['model_sha256']: raise ValueError('guard export mismatch')
    sources = {k:guard.SNAP/k for k in files}
    for k in ('chushogi-az','teacher.pt','az/eval_server.py','az/model.py','az/inference_batcher.py'):
        files[k]=az_cfg['files'][k]
        sources[k]=az.CHECKPOINT if k=='teacher.pt' else az.SNAP/k
    for k in ('chushogi-gen','az/eval_match.py','tests/ab_replay.py'):
        if files[k]!=az_cfg['files'][k]: raise ValueError('referee or rules interface changed')
    for k,h in files.items():
        target=SNAP/k
        target.parent.mkdir(exist_ok=True,parents=True)
        freeze(sources[k],target,h)
        target.chmod(0o555 if k.startswith('chushogi-') else 0o444)
    return files,az_cfg


def openings():
    with closing(Player(str(SNAP/'chushogi-gen'),'')) as ref:
        ref.cmd('rules lishogi','ok')
        used=set()
        if not (OUT/'config.json').exists():
            used=study.prev.protected(ref)
            for d in (study.prev.OUT,study.old.OUT,study.OUT):
                for r in study.task.read_archive(d/'plan.json.gz'):
                    used.update(study.task.input_key(c['sfen']) for c in [r,*r['children']])
                    ref.cmd('position sfen '+study.pilot.INITIAL+' moves '+' '.join(r['moves'][:10]),'ok')
                    used.add(study.task.input_key(ref.cmd('sfen','sfen')))
            for d in (study.prev.SOURCE,study.old.TRAJ,study.TRAJ):
                for path in d.glob('*.tsv'):
                    with path.open() as f: used.add(study.task.input_key(f.readline().split('\t')[0]))
            for v in load(study.task.OUT/'openings/config.json')['positions']:
                used.add(study.task.input_key(v['sfen']))
        suite=[]
        for i in range(max(CELLS.values())):
            moves,_=opening(ref,10 if i else 0,FIRST+i)
            sfen=ref.cmd('sfen','sfen')
            key=study.task.input_key(sfen)
            if i and key in used: raise ValueError(f'overlapping opening {FIRST+i}')
            used.add(key)
            suite.append(dict(pair=i,seed=FIRST+i,moves=moves,sfen=sfen))
    return suite


def prepare():
    files,old=freeze_files()
    cfg={k:old[k] for k in ('az_max_sims','az_batch','az_mate_nodes','az_probe_depth','az_probe_nodes',
        'az_opening_sampling_plies','az_perpetual_check_guard','grace_ms','cap','repetitions','rules',
        'teacher_step','threads_per_game','qdepth','gpu','cpu','evaluation')}
    cfg.update(driver=sha(__file__),files=files,guard_cfg=sha(guard.OUT/'config.json'),
        az_cfg=sha(az.OUT/'config.json'),revision=revision(),candidate=guard.MODEL,training_seed=1234200,
        teacher='iter_0642.pt',options_a=OPTIONS,options_b=[],openings=openings(),first_seed=FIRST,
        pairs={str(ms):n for ms,n in CELLS.items()},cores=list(guard.CORES),early_stop=False,
        bootstrap_seed=BOOT,resamples=50000,primary_ms=1000,
        endpoint='NNUE wins plus half draws. 95% percentile interval, whole opening pairs within each clock.',
        decision='Primary one-second interval above/below 0.5 favors NNUE/AlphaZero. Secondary 250 ms reported separately.',
        termination='referee board result, fourfold repetition, 1000-ply cap, time forfeits and resignation; no score adjudication',
        allocation='one single-thread player at a time per physical core, independent warmed CPU inference service per lane')
    manifest(OUT,cfg)
    return cfg


def lane(ms,core):
    n=CELLS[ms]//len(guard.CORES)
    return RUN/str(ms)/f'cpu{core:02d}',guard.CORES.index(core)*n,n


def play(core,cfg):
    for ms in CELLS:
        path,start,n=lane(ms,core)
        path.mkdir(parents=True,exist_ok=True)
        args=[sys.executable,'research/match.py',path,'--a',guard.MODEL,'--b','az','--checkpoint','teacher.pt',
            '--pairs',n,'--seed',FIRST+start,'--cpu',core,'--ms',ms,'--grace',cfg['grace_ms'],'--qdepth',cfg['qdepth'],
            '--opening',10,'--az-sims',cfg['az_max_sims'],'--az-batch',cfg['az_batch'],
            '--az-mate-nodes',cfg['az_mate_nodes'],'--az-probe-depth',cfg['az_probe_depth'],'--az-probe-nodes',cfg['az_probe_nodes']]
        if start: args.append('--all-openings')
        for option in OPTIONS: args.extend(('--opt-a',option))
        with (path/'worker.log').open('a') as log:
            subprocess.run(list(map(str,args)),cwd=SNAP,stdout=log,stderr=subprocess.STDOUT,check=True)


def collect(ms,cfg):
    games,blocks=[],[]
    for core in guard.CORES:
        path,start,n=lane(ms,core)
        block=load(path/'config.json')
        expect=dict(cpu=core,a=guard.MODEL,b='az',checkpoint='teacher.pt',opt_a=OPTIONS,opt_b=[],pairs=n,
            seed=FIRST+start,ms=ms,grace=cfg['grace_ms'],opening=10,all_openings=bool(start),threads=1,
            rules=cfg['rules'],occurrences=cfg['repetitions'],cap=cfg['cap'],gpu='none',qdepth=cfg['qdepth'],
            az_sims=cfg['az_max_sims'],az_batch=cfg['az_batch'],az_mate_nodes=cfg['az_mate_nodes'],
            az_probe_depth=cfg['az_probe_depth'],az_probe_nodes=cfg['az_probe_nodes'])
        if any(block[k]!=v for k,v in expect.items()): raise ValueError('changed lane settings')
        if any(cfg['files'][str((SNAP/k).relative_to(SNAP))]!=v for k,v in block['files'].items()):
            raise ValueError('lane hash mismatch')
        blocks.append(block)
        for j in range(n):
            seed_moves=cfg['openings'][start+j]['moves']
            for side in (0,1):
                g=load(path/f'game-{j:04d}-{side}.json')
                if (g['side_a'],g['pair'],g['opening'],g['moves'][:len(seed_moves)])!=(side,j,len(seed_moves),seed_moves):
                    raise ValueError('opening, colors or pair changed')
                games.append(dict(g,pair=start+j,cpu=core))
    scores=[g['score'] for g in games]
    pairs=np.array(scores).reshape(-1,2).mean(axis=1)
    rng=np.random.default_rng(cfg['bootstrap_seed']+ms)
    ci=np.quantile(rng.choice(pairs,(cfg['resamples'],len(pairs))).mean(axis=1),[.025,.975]).tolist()
    result=dict(ms=ms,games=len(games),pairs=len(pairs),wins=scores.count(1),draws=scores.count(.5),
        losses=scores.count(0),score=statistics.mean(scores),paired95=ci,pair_scores=pairs.tolist(),
        by_color={c:statistics.mean(scores[i::2]) for i,c in enumerate(('sente','gote'))},
        reasons=dict(Counter(g['reason'] for g in games)),protocol=sha(OUT/'config.json'))
    for nnue,key in [(True,'nnue'),(False,'az')]:
        moves=[t for g in games for i,t in enumerate(g['trace'],g['opening']) if (i%2==g['side_a'])==nnue]
        us=sum(t['us'] for t in moves)
        stats=dict(decisions=len(moves),median_ms=statistics.median(t['us'] for t in moves)/1000,
            decision_hours=us/3.6e9,median_nodes=statistics.median(t['nodes'] for t in moves),
            time_losses=sum(g['reason']=='time' and g['score']==int(not nnue) for g in games))
        if nnue:
            stats.update(median_depth=statistics.median(t['depth'] for t in moves),
                moves_with_rejections=sum(bool(t['guardrejected']) for t in moves),
                guard_probes=sum(t['guardprobes'] for t in moves),guard_us=sum(t['guardus'] for t in moves))
            if stats['guard_probes']==0: raise ValueError('guard inactive')
        result[key]=stats
    dest=OUT/f'games-{ms}.json.gz'
    pending=OUT/f'pending-{ms}.gz'
    study.pilot.archive(pending,{str(ms):dict(config=dict(pairs=len(pairs),blocks=blocks),games=games,summary=result)})
    subprocess.run([sys.executable,'tests/ab_replay.py',pending],cwd=SNAP,check=True)
    pending.replace(dest)
    save(OUT/f'summary-{ms}.json',dict(result,archive=sha(dest)))
    print(ms,'ms from NNUE side',result['wins'],result['draws'],result['losses'],result['score'],ci,flush=True)


def run():
    os.chdir(ROOT)
    if sys.argv[1:]==['--status']:
        for ms,n in CELLS.items(): print(ms,'ms',len(list((RUN/str(ms)).glob('cpu*/game-*.json'))),'/',2*n,'games')
        return
    if sys.argv[1:] or not set(guard.CORES)<=os.sched_getaffinity(0) or len({
        Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read_text() for c in guard.CORES
    })!=len(guard.CORES): raise ValueError('expected the fixed physical core allocation')
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'match.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=prepare()
        print('Frozen guarded signed-16 versus AZ 642, 36 pairs at 250 ms and 24 at 1000 ms.',flush=True)
        with ThreadPoolExecutor(len(guard.CORES)) as workers:
            list(workers.map(lambda c:play(c,cfg),guard.CORES))
        for ms in CELLS: collect(ms,cfg)


if __name__=='__main__':
    run()
