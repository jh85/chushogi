"""Run or resume the fixed 512-pair FastQLeaf strength match at 250 ms per move."""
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
from random import Random
import statistics
import subprocess
import sys

from teacher_match642 import freeze, load
from common import manifest, save, sha
from match import Player, opening

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT/'research/results'
RUN = ROOT/'research/runs/fast-qleaf642-250'
OUT = RESULTS/'fast-qleaf642-250'
SNAP = RUN/'snapshot'
CPUS = range(4, 12)
SEED = 1124200
PAIRS = 512
PER_CPU = PAIRS // len(CPUS)
OPTIONS_A = ['FastQLeaf=true', 'PVS=false', 'Advance=2']
OPTIONS_B = ['FastQLeaf=false', 'PVS=false', 'Advance=2']


def prepare():
    pvs = load(RESULTS/'pvs642-250/config.json')
    # The preflight used the new player and match runner, and the same referee and NNUE.
    hashes = {**pvs['files'],
              'chushogi-ab':'4af72f2459133c91d0bc3064839cf00a4297f7303940c15af85f2b42e2559b6b',
              'research/match.py':'b3e4b08510d6039c6ca3647bd62b9b142e3e93ae7c199d624ab4cddb2f0db3c5'}
    for name, digest in hashes.items():
        dest = SNAP/name
        preflight = ROOT/'research/runs/fast-qleaf642-preflight'/name
        original = {'candidate.nnue':RESULTS/'material-prior642/candidate.nnue',
                    'chushogi-ab':ROOT/'research/runs/fast-qleaf642/chushogi-ab'}.get(name, ROOT/name)
        source = next(p for p in (dest, preflight, original) if p.is_file())
        dest.parent.mkdir(parents=True, exist_ok=True)
        freeze(source, dest, digest)
        dest.chmod(0o555 if name in ('chushogi-gen','chushogi-ab') else 0o444)

    used = set()
    for name in ('pvs642-250', 'teacher-match642', 'material-prior642-250', 'material-prior642-vs-az642'):
        used.update(o['sfen'].rsplit(' ', 1)[0] for o in load(RESULTS/name/'config.json')['openings'])
    openings = []
    with closing(Player(str(SNAP/'chushogi-gen'), '')) as ref:
        ref.cmd('rules lishogi', 'ok')
        for seed in [*range(864200,864680), SEED-1]:
            opening(ref, 10, seed)
            used.add(ref.cmd('sfen', 'sfen').rsplit(' ', 1)[0])
        for seed in range(SEED, SEED+PAIRS):
            moves, _ = opening(ref, 10, seed)
            sfen = ref.cmd('sfen', 'sfen')
            key = sfen.rsplit(' ', 1)[0]
            if key in used:
                raise ValueError(f'repeated opening at seed {seed}')
            used.add(key)
            openings.append(dict(seed=seed, moves=moves, sfen=sfen))
    cfg = dict(revision=pvs['revision'], files=hashes, driver=sha(__file__), pairs=PAIRS,
               ms=250, grace_ms=40, qdepth=2, advance=2, rules='lishogi', occurrences=4,
               cap=1000, threads=1, gpu='none', cpus=list(CPUS), options_a=OPTIONS_A,
               options_b=OPTIONS_B, openings=openings, bootstrap_seed=SEED, bootstrap_samples=50000,
               primary='fixed sample, two-sided 95% percentile bootstrap over complete opening pairs',
               sensitivity='two-sided paired 95% Hoeffding')
    manifest(OUT, cfg)
    return cfg


def play(cpu):
    directory = RUN/f'cpu{cpu:02d}'
    directory.mkdir(exist_ok=True)
    seed = SEED + (cpu - CPUS.start) * PER_CPU
    cmd = [sys.executable, 'research/match.py', directory, '--a', 'candidate.nnue',
           '--b', 'candidate.nnue', '--pairs', PER_CPU, '--seed', seed, '--cpu', cpu,
           '--all-openings', '--opening', 10, '--ms', 250, '--grace', 40, '--qdepth', 2]
    for flag, options in [('--opt-a', OPTIONS_A), ('--opt-b', OPTIONS_B)]:
        for option in options:
            cmd.extend([flag, option])
    with (directory/'worker.log').open('a') as log:
        subprocess.run(list(map(str, cmd)), cwd=SNAP, stdout=log, stderr=subprocess.STDOUT, check=True)


def collect(cfg):
    blocks, games = [], []
    for cpu in CPUS:
        directory = RUN/f'cpu{cpu:02d}'
        first = (cpu - CPUS.start) * PER_CPU
        block = load(directory/'config.json')
        expected = dict(opt_a=OPTIONS_A, opt_b=OPTIONS_B, a='candidate.nnue', b='candidate.nnue',
                        ms=250, grace=40, qdepth=2, cpu=cpu, threads=1, pairs=PER_CPU, seed=SEED+first,
                        all_openings=True, opening=10, rules='lishogi', occurrences=4, cap=1000, gpu='none')
        if any(block[k] != v for k,v in expected.items()):
            raise ValueError(f'worker configuration mismatch on CPU {cpu}')
        for name, digest in block['files'].items():
            path = Path(name)
            key = str(path.relative_to(SNAP)) if path.is_absolute() else name
            if cfg['files'][key] != digest:
                raise ValueError(f'worker hash mismatch for {key}')
        blocks.append(block)
        for i in range(PER_CPU):
            for color in (0, 1):
                g = load(directory/f'game-{i:04d}-{color}.json')
                if (g['pair'], g['side_a'], g['opening']) != (i, color, 10) or (
                        g['moves'][:10] != cfg['openings'][first+i]['moves']):
                    raise ValueError(f'opening/color mismatch on CPU {cpu}, pair {i}')
                games.append({**g, 'pair':first+i, 'cpu':cpu})
    scores = Counter(g['score'] for g in games)
    pairs = [(a['score']+b['score'])/2 for a,b in zip(games[::2], games[1::2])]
    mean = statistics.mean(pairs)
    rng = Random(cfg['bootstrap_seed'])
    quantiles = statistics.quantiles(
        [sum(rng.choices(pairs, k=PAIRS))/PAIRS for _ in range(cfg['bootstrap_samples'])],
        n=40, method='inclusive')
    radius = math.sqrt(math.log(40)/(2*PAIRS))
    report = dict(games=len(games), pairs=PAIRS, wins=scores[1], draws=scores[.5], losses=scores[0],
                  score=mean, paired_bootstrap95=[quantiles[0],quantiles[-1]],
                  paired_hoeffding95=[max(0,mean-radius),min(1,mean+radius)],
                  reasons=dict(Counter(g['reason'] for g in games)))
    for label, side_a in [('fast_qleaf_on',True), ('fast_qleaf_off',False)]:
        turns = [t for g in games for ply,t in enumerate(g['trace'],g['opening'])
                 if (ply % 2 == g['side_a']) == side_a]
        report[label] = dict(decisions=len(turns), depths=dict(Counter(t['depth'] for t in turns)),
                             median_ms=statistics.median(t['us'] for t in turns)/1000,
                             median_nodes=statistics.median(t['nodes'] for t in turns),
                             time_losses=sum(g['reason']=='time' and g['score']==int(not side_a)
                                             for g in games))
    tmp = OUT/'games.tmp'
    archive = {'250':dict(config=dict(pairs=PAIRS,blocks=blocks), games=games, summary=report)}
    tmp.write_bytes(gzip.compress(json.dumps(archive,separators=(',',':')).encode(), mtime=0))
    subprocess.run([sys.executable, 'tests/ab_replay.py', tmp], cwd=SNAP, check=True)
    tmp.replace(OUT/'games.json.gz')
    save(OUT/'summary.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--status', action='store_true')
    if parser.parse_args().status:
        if (OUT/'summary.json').is_file():
            print((OUT/'summary.json').read_text())
        else:
            print(f'{len(list(RUN.glob("cpu*/game-*.json")))} of {2*PAIRS} games saved')
    else:
        RUN.mkdir(parents=True, exist_ok=True)
        with (RUN/'match.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            cores = {Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read_text()
                     for c in CPUS}
            if len(cores) != len(CPUS) or not set(CPUS) <= os.sched_getaffinity(0):
                raise ValueError('match requires separate physical cores 4 through 11')
            cfg = prepare()
            print(f'Frozen {PAIRS} opening pairs. Starting {len(CPUS)} workers.', flush=True)
            with ThreadPoolExecutor(len(CPUS)) as pool:
                list(pool.map(play, CPUS))
            collect(cfg)
