"""Play the frozen material-prior versus AlphaZero 642 protocol on separate cores."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing
from datetime import datetime, timezone
import fcntl
import gzip
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

from teacher_match642 import freeze, load
from common import manifest, save, sha
from match import Player, opening

ROOT = Path(__file__).resolve().parents[2]
NAME = 'material-prior642-vs-az642'
OUT = ROOT/'research/results'/NAME
RUN = ROOT/'research/runs'/NAME
SNAP = RUN/'snapshot'
CPUS = tuple(range(4, 16))
MODEL = 'research/results/material-prior642/candidate.nnue'
TEACHER = '/home/ei/Downloads/iter_0642.pt'


def snapshot(cfg):
    files = {**cfg['files'], **{p:sha(ROOT/p) for p in ('Makefile','research/common.py')}}
    for name, digest in files.items():
        target = {MODEL:'candidate.nnue', TEACHER:'teacher.pt'}.get(name,name)
        dest = SNAP/target
        dest.parent.mkdir(parents=True,exist_ok=True)
        freeze(ROOT/name, dest, digest)
        dest.chmod(0o555 if name in ('chushogi-az','chushogi-gen','chushogi-ab') else 0o444)
    with closing(Player(str(SNAP/'chushogi-gen'),'')) as ref:
        ref.cmd('rules lishogi','ok')
        for i, item in enumerate(cfg['openings']):
            moves,_ = opening(ref,10 if i else 0,cfg['seed']+i)
            if item != dict(pair=i,seed=cfg['seed']+i,moves=moves,sfen=ref.cmd('sfen','sfen')):
                raise ValueError(f'opening differs from protocol at pair {i}')
    return files


def lanes(pairs):
    for i,cpu in enumerate(CPUS):
        first = i*pairs//len(CPUS)
        yield cpu,first,(i+1)*pairs//len(CPUS)-first


def play(cfg, ms, cpu, first, count):
    directory = RUN/str(ms)/f'cpu{cpu:02d}'
    directory.mkdir(parents=True,exist_ok=True)
    args = ['taskset','-c',cpu,sys.executable,'research/match.py',directory,'--a','candidate.nnue',
            '--b','az','--checkpoint','teacher.pt','--pairs',count,'--seed',cfg['seed']+first,
            '--cpu',cpu,'--ms',ms,'--grace',cfg['grace_ms'],'--qdepth',cfg['qdepth'],'--opening',10,
            '--az-sims',cfg['az_max_sims'],'--az-batch',1,'--az-mate-nodes',cfg['az_mate_nodes'],
            '--az-probe-depth',cfg['az_probe_depth'],'--az-probe-nodes',cfg['az_probe_nodes']]
    if first:
        args.append('--all-openings')
    with (directory/'worker.log').open('a') as log:
        subprocess.run(list(map(str,args)),cwd=SNAP,stdout=log,stderr=subprocess.STDOUT,check=True)


def collect(cfg, ms, pairs):
    games, blocks = [], []
    for cpu,first,count in lanes(pairs):
        d = RUN/str(ms)/f'cpu{cpu:02d}'
        block = load(d/'config.json')
        expected = dict(ms=ms,seed=cfg['seed']+first,cpu=cpu,pairs=count,all_openings=bool(first),
                        a='candidate.nnue',b='az',checkpoint='teacher.pt',grace=cfg['grace_ms'],
                        opening=10,qdepth=cfg['qdepth'],az_batch=1,az_sims=cfg['az_max_sims'],
                        az_mate_nodes=cfg['az_mate_nodes'],az_probe_depth=cfg['az_probe_depth'],
                        az_probe_nodes=cfg['az_probe_nodes'],rules=cfg['rules'],gpu=cfg['gpu'],
                        occurrences=cfg['repetitions'],cap=cfg['cap'],threads=1)
        if any(block[k]!=v for k,v in expected.items()):
            raise ValueError(f'worker configuration mismatch at {d}')
        for path,digest in block['files'].items():
            filename = str((SNAP/path).relative_to(SNAP))
            upstream = {'candidate.nnue':MODEL,'teacher.pt':TEACHER}.get(filename,filename)
            if cfg['files'][upstream]!=digest:
                raise ValueError(f'worker file mismatch at {d}: {filename}')
        blocks.append(block)
        for i in range(count):
            for color in (0,1):
                g = load(d/f'game-{i:04d}-{color}.json')
                moves = cfg['openings'][first+i]['moves']
                if (g['pair'],g['side_a'],g['opening'],g['moves'][:len(moves)]) != (i,color,len(moves),moves):
                    raise ValueError(f'game assignment mismatch at {d}, pair {i}, side {color}')
                games.append({**g,'pair':first+i,'cpu':cpu})
    pair_scores = [(a['score']+b['score'])/2 for a,b in zip(games[::2],games[1::2])]
    score = statistics.mean(pair_scores)
    radius = math.sqrt(math.log(40)/(2*pairs))
    counts = Counter(g['score'] for g in games)
    report = dict(ms=ms,games=len(games),pairs=pairs,wins=counts[1],draws=counts[.5],losses=counts[0],
                  pair_scores=pair_scores,score=score,interval95=[max(0,score-radius),min(1,score+radius)],
                  reasons=dict(Counter(g['reason'] for g in games)))
    for name,is_a in [('candidate',True),('az',False)]:
        moves = [t for g in games for i,t in enumerate(g['trace'],g['opening']) if (i%2==g['side_a'])==is_a]
        report[name] = dict(decisions=len(moves),median_nodes=statistics.median(t['nodes'] for t in moves if 'nodes' in t),
                            median_ms=statistics.median(t['us'] for t in moves)/1000,
                            decision_hours=sum(t['us'] for t in moves)/3.6e9,
                            time_losses=sum(g['reason']=='time' and g['score']==int(not is_a) for g in games))
        if is_a:
            report[name]['median_depth'] = statistics.median(t['depth'] for t in moves if 'depth' in t)
    archive = OUT/f'games-{ms}.json.gz'
    tmp = archive.with_suffix('.tmp')
    record = {str(ms):dict(games=games,summary=report,config=dict(pairs=pairs,blocks=blocks))}
    tmp.write_bytes(gzip.compress(json.dumps(record,separators=(',',':')).encode(),mtime=0))
    subprocess.run([sys.executable,'tests/ab_replay.py',str(tmp)],cwd=SNAP,check=True)
    tmp.replace(archive)
    save(OUT/f'summary-{ms}.json',report)
    print(f"{ms} ms verified. Candidate W/D/L {counts[1]}/{counts[.5]}/{counts[0]}.",flush=True)


def progress():
    return ', '.join(f"{clock['ms']} ms: {len(list((RUN/str(clock['ms'])).glob('cpu*/game-*.json')))}/{2*clock['pairs']}"
                     for clock in load(OUT/'config.json')['clocks'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--status',action='store_true')
    if parser.parse_args().status:
        print(progress())
        return
    os.chdir(ROOT)
    cfg = load(OUT/'config.json')
    if not set(CPUS)<=os.sched_getaffinity(0) or len({
        Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read_text() for c in CPUS
    })!=len(CPUS):
        raise ValueError('expected twelve distinct physical cores on CPUs 4–15')
    if os.nice(0)<10:
        os.nice(10-os.nice(0))
    os.environ.update(MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        files = snapshot(cfg)
        manifest(RUN,dict(protocol=sha(OUT/'config.json'),files=files,driver=sha(__file__),cpus=list(CPUS),nice=os.nice(0)))
        for clock in cfg['clocks']:
            ms,pairs = clock['ms'],clock['pairs']
            print(f"{datetime.now(timezone.utc).isoformat()} starting {pairs} scored pairs at {ms} ms",flush=True)
            with ThreadPoolExecutor(len(CPUS)) as pool:
                pending = {pool.submit(play,cfg,ms,*lane) for lane in lanes(pairs)}
                while pending:
                    done,pending = wait(pending,timeout=60)
                    for future in done:
                        future.result()
                    print(datetime.now(timezone.utc).isoformat(),progress(),flush=True)
            collect(cfg,ms,pairs)


if __name__=='__main__':
    main()
