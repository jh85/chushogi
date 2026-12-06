"""Collect referee-scored counterfactuals for disagreements between the two frozen players."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
import fcntl
import gzip
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'research'), str(ROOT/'tests')]
from common import manifest, revision, save, sha
from match import INITIAL, Player, USI, eval_server, opening
from ab_replay import replay

NAME = 'disagreement-rollouts642'
RUN = ROOT/'research/runs'/NAME
OUT = ROOT/'research/results'/NAME
SNAP = ROOT/'research/runs/guard-vs-az642/snapshot'
OLD = ROOT/'research/results/guard-vs-az642/config.json'
DESIGN = ROOT/'research/experiments'/f'{NAME}.md'
CORES = tuple(range(4, 16))
WINDOWS = [(16,80), (80,180), (180,360)]
SOURCE = (170000, 16)
ROLLOUT = (60000, 8)
FIRST, MATCH_FIRST, BOOT = 1524200, 1534200, 1544200
OPTIONS = ['Advance=2','PVS=false','FastQLeaf=false','RootGuardNodes=2000']


def load(path):
    return json.loads(path.read_bytes())


def board(sfen):
    return ' '.join(sfen.split()[:3])


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    old = load(OLD)
    for name, digest in old['files'].items():
        if sha(SNAP/name) != digest:
            raise ValueError(f'changed frozen file {name}')
    if old['options_a'] != OPTIONS or old['teacher_step'] != 128600:
        raise ValueError('guard or teacher changed')
    hold = set()
    rng = random.Random(FIRST)
    for k in range(6):
        hold.update(rng.sample(list(range(k,36,6)),2))
    blocked = set()
    for path in (ROOT/'research/results').rglob('config.json'):
        if path == OUT/'config.json':
            continue
        cfg = load(path)
        for field in ('openings','positions'):
            rows = cfg.get(field)
            if isinstance(rows,list):
                blocked.update(board(r['sfen']) for r in rows if isinstance(r,dict) and 'sfen' in r)
    with closing(Player(str(SNAP/'chushogi-gen'),'')) as ref:
        ref.cmd('rules lishogi','ok')
        suites = {}
        for label, first, count in [('source',FIRST,36),('match',MATCH_FIRST,24)]:
            suite = []
            for i in range(count):
                moves,_ = opening(ref,10,first+i)
                sfen = ref.cmd('sfen','sfen')
                if board(sfen) in blocked: raise ValueError(f'duplicate opening {first+i}')
                blocked.add(board(sfen))
                entry = dict(id=i,seed=first+i,moves=moves,sfen=sfen)
                if label == 'source':
                    entry.update(split='holdout' if i in hold else 'train',side_ab=i%2,
                                 windows=[i%3,(i+1)%3])
                suite.append(entry)
            suites[label] = suite
    cfg = dict(design=sha(DESIGN), driver=sha(__file__), original_config=sha(OLD), files=old['files'],
               revision=revision(), rules='lishogi', occurrences=4, ply_cap=1000, source_work=SOURCE,
               rollout_work=ROLLOUT, windows=WINDOWS, max_trials=8, suites=suites, cores=CORES,
               fit_seed=1234200, qdepth=2, options=OPTIONS, match_ms=250, grace_ms=40, bootstrap=BOOT,
               source_seed=FIRST, match_seed=MATCH_FIRST, earlier_labels=sha(ROOT/'research/results/lion-encounters642/labels.json.gz'),
               broad_labels=sha(ROOT/'research/results/sibling-train642/labels.json.gz'))
    # Normalize tuples identically on creation and resume.
    cfg = json.loads(json.dumps(cfg))
    manifest(OUT,cfg)
    return cfg


def players(stack, port):
    result = []
    for binary, opts in [('chushogi-ab', ['EvalFile=prior-signed.nnue','QDepth=2',*OPTIONS]),
                         ('chushogi-az',['Eval=pipe',f'EvalPort={port}','Sims=16','Batch=1','MateNodes=5000',
                          'ProbeDepth=3','ProbeNodes=2000','PerpetualCheckGuard=false','OpeningSamplingPlies=0','Rules=lishogi'])]:
        p = stack.enter_context(closing(USI('./'+binary)))
        p.send('usi')
        p.read('usiok',time.monotonic()+15)
        for setting in opts:
            k,v = setting.split('=')
            p.send(f'setoption name {k} value {v}')
        p.ready()
        result.append(p)
    return result


def reset(engines,seed):
    engines[1].send(f'setoption name Seed value {seed}')
    for p in engines:
        p.send('usinewgame')


def choose(engine, moves, nodes):
    engine.send('position startpos moves '+' '.join(moves))
    engine.send(f'go nodes {nodes}')
    answer,_ = engine.read('bestmove',time.monotonic()+120)
    return answer.split()[1]


def step(ref,counts,move,ply):
    ref.cmd('move '+move,'ok')
    status = ref.cmd('status','status').split()
    key = board(ref.cmd('sfen','sfen'))
    counts[key] += 1
    if status[0] != 'playing':
        winner = {'sente':0,'gote':1}.get(status[-1])
        return status[0],winner
    if counts[key] >= 4:
        return 'repetition',None
    if ply >= 1000:
        return 'moveLimit',None
    return 'playing',None


def play_game(engines,ref,prefix,ab_side,work,seed,game_id):
    reset(engines,seed)
    ref.cmd('position sfen '+INITIAL,'ok')
    counts = Counter([board(INITIAL)])
    reason,winner = 'playing',None
    moves = list(prefix)
    for ply,m in enumerate(prefix,1):
        if reason != 'playing': raise ValueError('prefix after terminal')
        reason,winner = step(ref,counts,m,ply)
    while reason == 'playing':
        side = len(moves)%2
        which = int(side != ab_side)
        m = choose(engines[which],moves,work[which])
        if m == 'resign':
            reason,winner = 'resign',1-side
            break
        moves.append(m)
        reason,winner = step(ref,counts,m,len(moves))
    record = dict(pair=game_id,side_a=ab_side,moves=moves,opening=len(prefix),reason=reason,
                  score=.5 if winner is None else int(winner==ab_side),seed=seed,work=list(work))
    replay(record,ref)
    return record


def find_forks(engines,ref,spec,game):
    moves = game['moves']
    results = []
    for window in spec['windows']:
        lo,hi = WINDOWS[window]
        plies = list(range(lo,min(hi,len(moves))))
        seed = 100*spec['seed']+window
        random.Random(seed).shuffle(plies)
        inspected = []
        fork = None
        for ply in plies[:8]:
            prefix = moves[:ply]
            played_by = int(ply%2 != spec['side_ab'])
            reset(engines,spec['seed'])
            other = choose(engines[1-played_by],prefix,SOURCE[1-played_by])
            refpos = 'position sfen '+INITIAL+' moves '+' '.join(prefix)
            ref.cmd(refpos,'ok')
            sfen = ref.cmd('sfen','sfen')
            legal = set(ref.cmd('legal','legal').split())
            played = moves[ply]
            if played not in legal or (other!='resign' and other not in legal):
                raise ValueError('illegal nomination')
            inspected.append(dict(ply=ply,played=played,alternative=other))
            if other in ('resign',played):
                continue
            choices = (played,other) if played_by==0 else (other,played)
            children = []
            for move in choices:
                ref.cmd(refpos+' '+move,'ok')
                children.append(dict(move=move,sfen=ref.cmd('sfen','sfen')))
            if board(children[0]['sfen']) == board(children[1]['sfen']):
                continue
            fork = dict(seed=spec['seed'],split=spec['split'],window=window,ply=ply,moves=prefix,
                        sfen=sfen,children=children,played_by=played_by)
            break
        results.append(dict(window=window,inspected=inspected,fork=fork))
    return results


def work_lane(core,specs):
    os.sched_setaffinity(0,[core])
    os.chdir(SNAP)
    logdir = RUN/f'cpu{core:02d}'
    logdir.mkdir(exist_ok=True)
    with ExitStack() as stack:
        port = stack.enter_context(eval_server('teacher.pt',logdir))
        engines = players(stack,port)
        ref = stack.enter_context(closing(Player('./chushogi-gen','')))
        ref.cmd('rules lishogi','ok')
        for spec in specs:
            d = RUN/f"g{spec['id']:03d}"
            d.mkdir(exist_ok=True)
            gp = d/'source.json'
            if not gp.exists():
                save(gp,play_game(engines,ref,spec['moves'],spec['side_ab'],SOURCE,spec['seed'],spec['id']))
            source = load(gp)
            fp = d/'forks.json'
            if not fp.exists(): save(fp,find_forks(engines,ref,spec,source))
            for entry in load(fp):
                fork = entry['fork']
                if fork is None: continue
                for j,child in enumerate(fork['children']):
                    prefix = fork['moves']+[child['move']]
                    for side in (0,1):
                        path = d/f"w{fork['window']}-c{j}-s{side}.json"
                        if not path.exists():
                            seed = 100*spec['seed']+10*fork['window']+side
                            save(path,play_game(engines,ref,prefix,side,ROLLOUT,seed,spec['id']))


def package(cfg):
    result = []
    sources = []
    branches = []
    with closing(Player(str(SNAP/'chushogi-gen'),'')) as ref:
        ref.cmd('rules lishogi','ok')
        for spec in cfg['suites']['source']:
            d=RUN/f"g{spec['id']:03d}"
            source=load(d/'source.json')
            if (source['moves'][:10],source['side_a'],source['work'],source['seed']) != (
                    spec['moves'],spec['side_ab'],list(SOURCE),spec['seed']):
                raise ValueError('source provenance mismatch')
            replay(source,ref)
            sources.append(source)
            for e in load(d/'forks.json'):
                r=e['fork']
                if r is None: continue
                assert r['moves']==source['moves'][:r['ply']] and r['seed']==spec['seed'] and r['split']==spec['split']
                assert source['moves'][r['ply']]==r['children'][r['played_by']]['move']
                for c,ch in enumerate(r['children']):
                    points=[]
                    for s in (0,1):
                        g=load(d/f"w{r['window']}-c{c}-s{s}.json")
                        n=r['ply']+1
                        assert (g['side_a'],g['opening'],g['moves'][:n],g['work'],g['seed'])==(
                            s,n,r['moves']+[ch['move']],list(ROLLOUT),100*r['seed']+10*r['window']+s)
                        replay(g,ref)
                        points.append(g['score'] if s==r['ply']%2 else 1-g['score'])
                        branches.append(dict(g,window=r['window'],child=c))
                    ch['mover_points_by_ab_side']=points
                    ch['train_target']=(sum(points)+.5)/3
                result.append(r)
    for name,records in [('sources',sources),('continuations',branches),('labels',result)]:
        path=OUT/(name+'.json.gz')
        temp=path.with_suffix('.tmp')
        temp.write_bytes(gzip.compress(json.dumps(records,separators=(',',':')).encode(),mtime=0))
        temp.replace(path)
    print(f'{len(sources)} sources, {len(result)} labeled roots, {len(branches)} continuations verified',flush=True)


def status():
    print('Sources',len(list(RUN.glob('g*/source.json'))),'/ 36, nomination sheets',
          len(list(RUN.glob('g*/forks.json'))),', completed continuations',len(list(RUN.glob('g*/w*-c*-s*.json'))),
          ', strength games',len(list((RUN/'match').glob('cpu*/game-*.json'))),'/ 48')


if __name__=='__main__':
    if sys.argv[1:]==['--status']:
        status()
    elif not sys.argv[1:]:
        RUN.mkdir(parents=True,exist_ok=True)
        with (RUN/'data.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            cfg=prepare()
            if not set(CORES)<=os.sched_getaffinity(0) or len({
                Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read_text() for c in CORES
            })!=len(CORES): raise ValueError('need fixed physical cores 4-15')
            with ProcessPoolExecutor(len(CORES)) as pool:
                jobs=[pool.submit(work_lane,c,cfg['suites']['source'][i::len(CORES)]) for i,c in enumerate(CORES)]
                for job in jobs: job.result()
            package(cfg)
    else:
        raise SystemExit('use --status or no arguments')
