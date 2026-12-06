"""Direct fixed-sample CPU match between the frozen iteration 642 teacher and its student."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import fcntl
import gzip
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import manifest, revision, save, sha, source_digest
from match import Player, opening

ROOT = Path('research/runs/teacher-match642')
OUT = Path('research/results/teacher-match642')
STUDENT = Path('research/models/az642-signed16.nnue')
STUDENT_HASH = '1058a93802a24991fc16a980072cddaa5f8c5518713d6caed17ad404d4ad2445'
TEACHER_HASH = 'e3650200b807855e6c596c31854b04e97c642833612c47da2f658649f4903c3e'
SEED = 964200
CPUS = tuple(range(16))
CELLS = ((250,32), (1000,16))


def load(path):
    return json.loads(path.read_text())


def freeze(path, dest, digest):
    if sha(path) != digest:
        raise ValueError(f'unexpected weights in {path}')
    if not dest.exists():
        tmp = dest.with_suffix('.tmp')
        shutil.copyfile(path,tmp)
        if sha(tmp) != digest:
            raise ValueError(f'weights changed during copy of {path}')
        tmp.replace(dest)
    if sha(dest) != digest:
        raise ValueError(f'wrong frozen weights at {dest}')


def opening_suite():
    boards = set()
    with closing(Player('./chushogi-gen','')) as ref:
        # Check the 642 corpus, student-selection match, and previous 542 AZ match.
        for seeds in (range(864200,864680),range(894200,894216),range(95001,95032)):
            for seed in seeds:
                opening(ref,10,seed)
                boards.add(ref.cmd('sfen','sfen'))
        suite = []
        for i in range(max(pairs for _,pairs in CELLS)):
            moves,_ = opening(ref,10 if i else 0,SEED+i)
            sfen = ref.cmd('sfen','sfen')
            if sfen in boards:
                raise ValueError(f'opening {i} overlaps an earlier board')
            boards.add(sfen)
            suite.append(dict(pair=i,seed=SEED+i,moves=moves,sfen=sfen))
        return suite


def run_block(cpu, ms, pairs):
    n = pairs//len(CPUS)
    d = ROOT/str(ms)/f'block{cpu:02d}'
    d.mkdir(parents=True,exist_ok=True)
    cmd = [sys.executable,'research/match.py',d,'--a',ROOT/'student.nnue','--b','az',
           '--checkpoint',ROOT/'iter_0642.pt','--cpu',cpu,'--pairs',n,'--seed',SEED+cpu*n,
           '--opening',10,'--qdepth',2,'--ms',ms,'--grace',40,'--az-sims',1000000,
           '--az-batch',1,'--az-mate-nodes',5000,'--az-probe-depth',3,'--az-probe-nodes',2000]
    if cpu:
        cmd.append('--all-openings')
    with (d/'worker.log').open('a') as log:
        subprocess.run(list(map(str,cmd)),stdout=log,stderr=subprocess.STDOUT,check=True)


def collect(ms, pairs, suite):
    blocks, games = [], []
    for cpu in CPUS:
        d = ROOT/str(ms)/f'block{cpu:02d}'
        cfg = load(d/'config.json')
        n = pairs//len(CPUS)
        assert (cfg['cpu'],cfg['seed'],cfg['pairs']) == (cpu,SEED+cpu*n,n)
        assert cfg['files'][str(ROOT/'student.nnue')]==STUDENT_HASH
        assert cfg['files'][str(ROOT/'iter_0642.pt')]==TEACHER_HASH
        blocks.append(cfg)
        for i in range(n):
            pair = cpu*n+i
            for side in (0,1):
                g = load(d/f'game-{i:04d}-{side}.json')
                assert (g['pair'],g['side_a']) == (i,side)
                assert g['moves'][:g['opening']] == suite[pair]['moves']
                games.append({**g,'pair':pair,'cpu':cpu})
    scores = [g['score'] for g in games]
    pair_scores = [statistics.mean(scores[i:i+2]) for i in range(0,len(scores),2)]
    mean = statistics.mean(pair_scores)
    radius = math.sqrt(math.log(40)/(2*pairs))
    summary = dict(ms=ms,pairs=pairs,games=len(scores),wins=scores.count(1),draws=scores.count(.5),
                   losses=scores.count(0),score=mean,interval95=[max(0,mean-radius),min(1,mean+radius)],
                   pair_scores=pair_scores,reasons=dict(Counter(g['reason'] for g in games)),
                   time_losses_student=sum(g['reason']=='time' and g['score']==0 for g in games),
                   time_losses_teacher=sum(g['reason']=='time' and g['score']==1 for g in games),
                   mean_plies=statistics.mean(len(g['moves']) for g in games))
    for name, student in [('student',True),('teacher',False)]:
        trace = [t for g in games for i,t in enumerate(g['trace'],g['opening'])
                 if ((i%2==g['side_a'])==student)]
        nodes = [t['nodes'] for t in trace if 'nodes' in t]
        depths = [t['depth'] for t in trace if 'depth' in t]
        summary[name]=dict(decisions=len(trace),median_nodes=statistics.median(nodes) if nodes else None,
                           median_depth=statistics.median(depths) if depths else None,
                           seconds=sum(t['us'] for t in trace)/1e6)
    record = {str(ms):dict(config=dict(pairs=pairs,blocks=blocks),games=games,summary=summary)}
    archive = OUT/f'games-{ms}.json.gz'
    tmp = archive.with_suffix('.tmp')
    tmp.write_bytes(gzip.compress(json.dumps(record,separators=(',',':')).encode(),mtime=0))
    subprocess.run([sys.executable,'tests/ab_replay.py',str(tmp)],check=True)
    tmp.replace(archive)
    save(OUT/f'summary-{ms}.json',summary)
    print(f'{ms} ms: {summary["wins"]} wins, {summary["draws"]} draws, {summary["losses"]} losses',
          flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    args=parser.parse_args()
    if not set(CPUS)<=os.sched_getaffinity(0):
        parser.error('the design uses CPUs 0 through 15')
    siblings={Path(f'/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list').read_text() for i in CPUS}
    if len(siblings)!=len(CPUS):
        parser.error('the selected CPUs must represent distinct physical cores')
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        freeze(STUDENT,ROOT/'student.nnue',STUDENT_HASH)
        freeze(args.checkpoint,ROOT/'iter_0642.pt',TEACHER_HASH)
        suite=opening_suite()
        manifest(OUT,dict(student=STUDENT_HASH,teacher=TEACHER_HASH,teacher_step=128600,
                          cells_ms_pairs=[list(c) for c in CELLS],primary_ms=250,grace_ms=40,
                          cpus=list(CPUS),seed=SEED,openings=suite,rules='lishogi',repetitions=4,cap=1000,
                          qdepth=2,pvs=False,az_batch=1,az_max_sims=1000000,az_mate_nodes=5000,
                          az_probe_depth=3,az_probe_nodes=2000,gpu='none',revision=revision(),
                          source_digest=source_digest(),files={str(p):sha(p) for p in
                          [Path(__file__),Path('research/match.py'),Path('az/eval_server.py'),
                           Path('az/model.py'),Path('chushogi-ab'),Path('chushogi-az'),Path('chushogi-gen')]},
                          scoring='student wins + half draws; individual 95% paired Hoeffding bounds'))
        for ms,pairs in CELLS:
            print(f'Playing {pairs} opening pairs at {ms} ms per move',flush=True)
            with ThreadPoolExecutor(len(CPUS)) as pool:
                list(pool.map(lambda cpu:run_block(cpu,ms,pairs),CPUS))
            collect(ms,pairs,suite)


if __name__=='__main__':
    main()
