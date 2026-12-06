"""Isolate the iteration 642 student's evaluator using the teacher match openings."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

from teacher_match642 import CPUS, SEED, STUDENT, STUDENT_HASH, freeze, load
from common import manifest, revision, save, sha, source_digest

RUN = Path('research/runs/handcrafted-match642')
OUT = Path('research/results/handcrafted-match642')
DESIGN = Path('research/results/teacher-match642/config.json')
NET = RUN/'student.nnue'
PAIRS = 32
MS = 250
GRACE = 40


def play(cpu):
    n = PAIRS // len(CPUS)
    d = RUN/f'block{cpu:02d}'
    d.mkdir(parents=True, exist_ok=True)
    args = [sys.executable, 'research/match.py', d, '--cpu', cpu, '--pairs', n,
            '--seed', SEED + cpu*n, '--a', NET, '--b', 'handcrafted',
            '--ms', MS, '--grace', GRACE, '--opening', 10, '--qdepth', 2]
    if cpu:
        args.append('--all-openings')
    with (d/'worker.log').open('a') as log:
        subprocess.run(list(map(str, args)), stdout=log, stderr=subprocess.STDOUT, check=True)
    return dict(config=load(d/'config.json'), summary=load(d/'summary.json'),
                games=[load(d/f'game-{i:04d}-{side}.json') for i in range(n) for side in (0,1)])


def main():
    design = load(DESIGN)
    suite = design['openings']
    assert len(suite) == PAIRS and PAIRS % len(CPUS) == 0
    assert list(CPUS) == design['cpus'] and set(CPUS) <= os.sched_getaffinity(0)
    siblings = {Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read_text() for c in CPUS}
    assert len(siblings) == len(CPUS)
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        freeze(STUDENT, NET, STUDENT_HASH)
        files = ('chushogi-ab', 'chushogi-gen', 'research/match.py')
        for p in files:
            assert sha(p) == design['files'][p], f'teacher comparison used a different {p}'
        manifest(OUT, dict(files={str(p):sha(p) for p in (*files, __file__, DESIGN, NET)},
                           revision=revision(), source=source_digest(), cpus=list(CPUS), pairs=PAIRS,
                           ms=MS, grace=GRACE, qdepth=2, pvs=False, advance=2, seed=SEED,
                           rules='lishogi', repetitions=4, cap=1000))
        with ThreadPoolExecutor(len(CPUS)) as pool:
            blocks = list(pool.map(play, CPUS))
        games = []
        for cpu, block in zip(CPUS, blocks):
            cfg = block['config']
            assert cfg['cpu']==cpu and cfg['files'][str(NET)]==STUDENT_HASH
            for g in block['games']:
                opening = suite[cpu * cfg['pairs'] + g['pair']]
                assert g['moves'][:g['opening']] == opening['moves']
                games.append(g)
        tmp = OUT/'games.tmp'
        tmp.write_bytes(gzip.compress(json.dumps(dict(enumerate(blocks)), separators=(',',':')).encode(), mtime=0))
        subprocess.run([sys.executable, 'tests/ab_replay.py', str(tmp)], check=True)
        tmp.replace(OUT/'games.json.gz')
        counts = Counter(g['score'] for g in games)
        pair_scores = [(g['score']+h['score'])/2 for g,h in zip(games[::2], games[1::2])]
        mean = statistics.mean(pair_scores)
        half_width = math.sqrt(math.log(40)/(2*PAIRS))
        summary = dict(wins=counts[1], draws=counts[.5], losses=counts[0], pairs=PAIRS,
                       games=len(games), score=mean, pair_scores=pair_scores,
                       interval95=[max(0,mean-half_width), min(1,mean+half_width)],
                       reasons=dict(Counter(g['reason'] for g in games)),
                       time_losses_student=sum(g['reason']=='time' and g['score']==0 for g in games),
                       time_losses_handcrafted=sum(g['reason']=='time' and g['score']==1 for g in games),
                       decision_hours=sum(t['us'] for g in games for t in g['trace'])/3.6e9)
        save(OUT/'summary.json', summary)
        print(f'{counts[1]} student wins, {counts[.5]} draws, {counts[0]} losses', flush=True)


if __name__ == '__main__':
    main()
