"""One-second, fixed-sample comparison of the selected sibling-trained NNUE and AZ 642."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

from teacher_match642 import freeze, load
from common import manifest, revision, save, sha
from match import INITIAL, Player, opening

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT/'research/results'
PRIOR = 'material-prior642-vs-az642'
NAME = 'sibling-train642-vs-az642'
OLD_RUN = ROOT/'research/runs'/PRIOR
RUN = ROOT/'research/runs'/NAME
OUT = RESULTS/NAME
SNAP = RUN/'snapshot'
TRAIN = RESULTS/'sibling-train642'
NET = TRAIN/'training/value-ranking.nnue'
CHECKPOINT = Path('/home/ei/Downloads/iter_0642.pt')
CPUS = tuple(range(4, 16))
PAIRS = 96
FIRST = 1184200
MS = 1000


def openings():
    import sibling_train642 as task
    protected = set()
    with closing(Player(str(SNAP/'chushogi-gen'), '')) as ref:
        ref.cmd('rules lishogi', 'ok')
        protected.update(task.pilot.protected_boards(ref))
        protected.update(task.pilot.board_key(r['sfen']) for r in load(TRAIN/'openings/config.json')['positions'])
        for cell in (TRAIN, task.pilot.OUT):
            for row in task.read_archive(cell/'labels.json.gz'):
                protected.update(task.pilot.board_key(c['sfen']) for c in [row, *row['children']])
            for game in task.read_archive(cell/'trajectories.json.gz').values():
                ref.cmd('position sfen '+INITIAL+' moves '+' '.join(game['moves'][:10]), 'ok')
                protected.add(task.pilot.board_key(ref.cmd('sfen','sfen')))
        for suite, name in [('games.json.gz','handcrafted'), ('games-24.json.gz','24')]:
            games = task.read_archive(RESULTS/'material-prior642'/suite)[name]['games']
            for g in games[::2]:
                ref.cmd('position sfen '+INITIAL+' moves '+' '.join(g['moves'][:10]), 'ok')
                protected.add(task.pilot.board_key(ref.cmd('sfen','sfen')))
        for group, count in [('train-games',432), ('test-games',48)]:
            paths = list((ROOT/'research/runs/distill642'/group).glob('*.tsv'))
            if len(paths) != count:
                raise ValueError(f'incomplete 642 corpus for {group}')
            for path in paths:
                protected.update(task.pilot.board_key(s.split('\t')[0]) for s in path.read_text().splitlines())
        keys = {task.input_key(s+' 1') for s in protected}
        suite = []
        for i in range(PAIRS):
            moves, _ = opening(ref, 10 if i else 0, FIRST+i)
            sfen = ref.cmd('sfen','sfen')
            key = task.input_key(sfen)
            if i and key in keys:
                raise ValueError(f'opening collision at {FIRST+i}')
            keys.add(key)
            suite.append(dict(pair=i,seed=FIRST+i,moves=moves,sfen=sfen))
    return suite


def prepare():
    old = load(RESULTS/PRIOR/'config.json')
    prior_run = load(OLD_RUN/'config.json')
    if prior_run['protocol'] != sha(RESULTS/PRIOR/'config.json'):
        raise ValueError('old snapshot does not match the scored one-second experiment')
    fit = load(TRAIN/'training/summary.json')
    digest = load(TRAIN/'match/config.json')['contender']
    if fit['selected'] != NET.stem or digest != fit['models'][NET.stem]['sha256']:
        raise ValueError('candidate differs from the previous scored match')
    files = {}
    for path, expected in prior_run['files'].items():
        if path == 'research/results/material-prior642/candidate.nnue':
            name, source, expected = 'candidate.nnue', NET, digest
        elif path == str(CHECKPOINT):
            name, source = 'teacher.pt', CHECKPOINT
        else:
            name, source = path, OLD_RUN/'snapshot'/path
        if path in old['files'] and path != 'research/results/material-prior642/candidate.nnue' and expected != old['files'][path]:
            raise ValueError(f'baseline protocol mismatch for {path}')
        dest = SNAP/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        freeze(source, dest, expected)
        dest.chmod(0o555 if name.startswith('chushogi-') else 0o444)
        files[name] = expected
    cfg = {k:old[k] for k in ('grace_ms','threads_per_game','qdepth','pvs','advance','az_max_sims',
           'az_mate_nodes','az_probe_depth','az_probe_nodes','az_opening_sampling_plies','az_perpetual_check_guard',
           'cap','rules','repetitions','cpu','gpu','evaluation','teacher_step')}
    batch_sizes = {load(OLD_RUN / str(MS) / f'cpu{cpu:02d}' / 'config.json')['az_batch'] for cpu in CPUS}
    if batch_sizes != {1}:
        raise ValueError('unexpected AZ batch size in prior workers')
    cfg.update(candidate=NET.name, checkpoint=CHECKPOINT.name, files=files, revision=revision(), az_batch=1,
               driver=sha(__file__), baseline_protocol=prior_run['protocol'], openings=openings(),
               ms=MS,pairs=PAIRS,cpus=list(CPUS),nice=os.nice(0),first_seed=FIRST,fast_q_leaf=False,
               interval='fixed-sample two-sided 95% paired Hoeffding; NNUE win=1, draw=0.5',
               early_stop=False)
    manifest(OUT, cfg)
    return cfg


def lane(cpu):
    n = PAIRS//len(CPUS)
    first = CPUS.index(cpu)*n
    return RUN/f'cpu{cpu:02d}', first, n


def play(cpu,cfg):
    path, first, n = lane(cpu)
    path.mkdir(exist_ok=True)
    args = ['taskset','-c',cpu,sys.executable,'research/match.py',path,'--a','candidate.nnue',
            '--b','az','--checkpoint','teacher.pt','--pairs',n,'--seed',FIRST+first,
            '--cpu',cpu,'--ms',MS,'--grace',cfg['grace_ms'],'--qdepth',cfg['qdepth'],'--opening',10,
            '--az-sims',cfg['az_max_sims'],'--az-batch',cfg['az_batch'],'--az-mate-nodes',cfg['az_mate_nodes'],
            '--az-probe-depth',cfg['az_probe_depth'],'--az-probe-nodes',cfg['az_probe_nodes']]
    if first:
        args.append('--all-openings')
    with (path/'worker.log').open('a') as log:
        subprocess.run(list(map(str,args)),cwd=SNAP,stdout=log,stderr=subprocess.STDOUT,check=True)


def collect(cfg):
    import gzip
    games, blocks = [], []
    for cpu in CPUS:
        path, first, n = lane(cpu)
        block = load(path/'config.json')
        expected = dict(ms=MS,cpu=cpu,pairs=n,seed=FIRST+first,all_openings=bool(first),a='candidate.nnue',b='az',
                        checkpoint='teacher.pt',opening=10,grace=cfg['grace_ms'],qdepth=cfg['qdepth'],opt_a=[],opt_b=[],
                        az_batch=cfg['az_batch'],az_sims=cfg['az_max_sims'],az_mate_nodes=cfg['az_mate_nodes'],
                        az_probe_depth=cfg['az_probe_depth'],az_probe_nodes=cfg['az_probe_nodes'],
                        rules=cfg['rules'],cap=cfg['cap'],occurrences=cfg['repetitions'],threads=1,gpu='none')
        if any(block[k]!=v for k,v in expected.items()):
            raise ValueError(f'settings changed on CPU {cpu}')
        for name,digest in block['files'].items():
            if cfg['files'][str((SNAP/name).relative_to(SNAP))] != digest:
                raise ValueError(f'wrong frozen file {name}')
        blocks.append(block)
        for i in range(n):
            moves = cfg['openings'][first+i]['moves']
            for side in (0,1):
                g = load(path/f'game-{i:04d}-{side}.json')
                if (g['side_a'],g['pair'],g['opening'],g['moves'][:len(moves)]) != (side,i,len(moves),moves):
                    raise ValueError('unexpected game assignment')
                games.append(dict(g,pair=first+i,cpu=cpu))
    pairs = [(a['score']+b['score'])/2 for a,b in zip(games[::2], games[1::2], strict=True)]
    score = statistics.mean(pairs)
    radius = math.sqrt(math.log(40)/(2*len(pairs)))
    lo, hi = max(0,score-radius), min(1,score+radius)
    counts = Counter(g['score'] for g in games)
    report = dict(ms=MS,pairs=PAIRS,games=len(games),wins=counts[1],draws=counts[.5],losses=counts[0],score=score,
                  interval95=[lo,hi],pair_scores=pairs,reasons=dict(Counter(g['reason'] for g in games)))
    for name,is_a in [('nnue',True),('alphazero',False)]:
        trace = [t for g in games for i,t in enumerate(g['trace'],g['opening']) if (i%2==g['side_a'])==is_a]
        nodes = [t['nodes'] for t in trace if 'nodes' in t]
        report[name] = dict(median_nodes=statistics.median(nodes) if nodes else None,
                            median_ms=statistics.median(t['us'] for t in trace)/1000 if trace else None,
                            decision_hours=sum(t['us'] for t in trace)/3.6e9,
                            time_losses=sum(g['reason']=='time' and g['score']==int(not is_a) for g in games))
        if is_a:
            depths = [t['depth'] for t in trace if 'depth' in t]
            report[name]['median_depth'] = statistics.median(depths) if depths else None
    tmp = OUT/'pending-games.gz'
    record = {'1000':dict(config=dict(pairs=PAIRS,blocks=blocks),games=games,summary=report)}
    tmp.write_bytes(gzip.compress(json.dumps(record,separators=(',',':')).encode(),mtime=0))
    subprocess.run([sys.executable,'tests/ab_replay.py',str(tmp)],cwd=SNAP,check=True)
    tmp.replace(OUT/'games.json.gz')
    conclusion = ('The interval favors the NNUE engine.' if lo>.5 else 'The interval favors AlphaZero.' if hi<.5
                  else 'The interval includes 50%, leaving the strength ordering unresolved.')
    (OUT/'REPORT.md').write_text(f'# Value-plus-ranking NNUE against AlphaZero 642\n\n'
        f'The NNUE engine won {counts[1]}, drew {counts[.5]} and lost {counts[0]} at one second per move. '
        f'Its score was {score:.1%} on {PAIRS} color-reversed pairs, with a paired 95% Hoeffding interval '
        f'of {lo:.1%}–{hi:.1%}. {conclusion} Every game passed referee replay.\n\n'
        'Both players used one Ryzen 9 9955HX CPU core per game under lishogi rules. '
        'The previous NNUE scored 25.0% against the same teacher at this clock. The two matches used '
        'different randomized openings, so the difference in scores is descriptive.\n')
    save(OUT/'summary.json',report)
    print((OUT/'REPORT.md').read_text(),flush=True)


def status():
    if (OUT/'summary.json').exists():
        return (OUT/'REPORT.md').read_text().strip()
    count = len(list(RUN.glob('cpu*/game-*.json')))
    return f'{count}/{2*PAIRS} scored games saved'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--status',action='store_true')
    if parser.parse_args().status:
        print(status())
        return
    os.chdir(ROOT)
    if not set(CPUS)<=os.sched_getaffinity(0) or len({Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read_text() for c in CPUS})!=len(CPUS):
        raise ValueError('expected separate physical cores 4–15')
    if PAIRS%len(CPUS):
        raise ValueError('expected a whole number of pairs per lane')
    if os.nice(0)<10:
        os.nice(10-os.nice(0))
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'match.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg = prepare()
        print(datetime.now().astimezone().isoformat(), 'Frozen suite; starting 12 lanes.',flush=True)
        with ThreadPoolExecutor(len(CPUS)) as pool:
            pending = {pool.submit(play,cpu,cfg) for cpu in CPUS}
            while pending:
                finished,pending = wait(pending,timeout=60)
                for future in finished:
                    future.result()
                print(datetime.now().astimezone().isoformat(),status(),flush=True)
        collect(cfg)


if __name__=='__main__':
    main()
