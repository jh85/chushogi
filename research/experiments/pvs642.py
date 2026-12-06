"""Run or resume the paired 250 ms PVS experiment with the frozen 642 player."""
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
from match import opening, Player

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'research/results'
OUT = RESULTS / 'pvs642-250'
RUN = ROOT / 'research/runs/pvs642-250'
SNAP = RUN / 'snapshot'
CPUS = range(4, 12)
PAIRS = 160
PER_CPU = PAIRS // len(CPUS)
SEED = 1114200


def prepare():
    previous = load(RESULTS / 'material-prior642-250/config.json')
    for name, digest in previous['files'].items():
        dest = SNAP / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        archived = ROOT / 'research/runs/material-prior642-250/snapshot' / name
        src = RESULTS/'material-prior642/candidate.nnue' if name == 'candidate.nnue' else ROOT/name
        freeze(dest if dest.exists() else archived if archived.exists() else src, dest, digest)
        dest.chmod(0o555 if name.startswith('chushogi-') else 0o444)
    used = {item['sfen'].rsplit(' ', 1)[0] for cfg in (
        previous, load(RESULTS/'material-prior642-vs-az642/config.json'),
        load(RESULTS/'teacher-match642/config.json')) for item in cfg['openings']}
    openings = []
    with closing(Player(str(SNAP/'chushogi-gen'), '')) as ref:
        ref.cmd('rules lishogi', 'ok')
        for seed in range(SEED, SEED + PAIRS):
            moves, _ = opening(ref, 10, seed)
            board = ref.cmd('sfen', 'sfen')
            key = board.rsplit(' ', 1)[0]
            if key in used:
                raise ValueError(f'duplicate opening at seed {seed}')
            used.add(key)
            openings.append(dict(seed=seed, moves=moves, sfen=board))
    config = dict(files=previous['files'], revision=previous['revision'], driver=sha(__file__),
                  pairs=PAIRS, ms=250, grace_ms=40, qdepth=2, advance=2, threads=1, gpu='none',
                  rules='lishogi', occurrences=4, cap=1000, cpus=list(CPUS), openings=openings,
                  pvs_a=True, pvs_b=False, bootstrap_seed=SEED, bootstrap_samples=50000,
                  primary='fixed sample, percentile 95% bootstrap over complete opening pairs',
                  sensitivity='paired two-sided 95% Hoeffding')
    manifest(OUT, config)
    return config


def play(cpu):
    directory = RUN / f'cpu{cpu:02d}'
    directory.mkdir(exist_ok=True)
    first = (cpu - CPUS.start) * PER_CPU
    cmd = [sys.executable, 'research/match.py', directory, '--a', 'candidate.nnue',
           '--b', 'candidate.nnue', '--opt-a', 'PVS=true', '--opt-b', 'PVS=false',
           '--pairs', PER_CPU, '--seed', SEED + first, '--cpu', cpu, '--all-openings',
           '--opening', 10, '--ms', 250, '--grace', 40, '--qdepth', 2]
    with (directory/'worker.log').open('a') as log:
        subprocess.run(list(map(str, cmd)), cwd=SNAP, stdout=log, stderr=subprocess.STDOUT, check=True)


def collect(cfg):
    games, blocks = [], []
    for cpu in CPUS:
        d = RUN / f'cpu{cpu:02d}'
        block = load(d/'config.json')
        first = (cpu - CPUS.start) * PER_CPU
        expected = dict(opt_a=['PVS=true'], opt_b=['PVS=false'], a='candidate.nnue',
                        b='candidate.nnue', ms=250, grace=40, qdepth=2, cpu=cpu, threads=1,
                        pairs=PER_CPU, seed=SEED+first, all_openings=True, opening=10,
                        rules='lishogi', occurrences=4, cap=1000, gpu='none')
        if any(block[k] != v for k, v in expected.items()):
            raise ValueError(f'configuration mismatch for CPU {cpu}')
        for name, digest in block['files'].items():
            path = Path(name)
            key = str(path.relative_to(SNAP)) if path.is_absolute() else name
            if cfg['files'][key] != digest:
                raise ValueError(f'file mismatch for {key}')
        blocks.append(block)
        for i in range(PER_CPU):
            for color in (0, 1):
                g = load(d/f'game-{i:04d}-{color}.json')
                if (g['pair'], g['side_a'], g['opening']) != (i, color, 10) or (
                        g['moves'][:10] != cfg['openings'][first+i]['moves']):
                    raise ValueError(f'opening or color mismatch for CPU {cpu}, pair {i}')
                games.append({**g, 'pair':first+i, 'cpu':cpu})
    scores = Counter(g['score'] for g in games)
    pairs = [(a['score'] + b['score']) / 2 for a, b in zip(games[::2], games[1::2])]
    mean = statistics.mean(pairs)
    rng = Random(cfg['bootstrap_seed'])
    quantiles = statistics.quantiles(
        [sum(rng.choices(pairs, k=PAIRS))/PAIRS for _ in range(cfg['bootstrap_samples'])],
        n=40, method='inclusive')
    radius = math.sqrt(math.log(40)/(2*PAIRS))
    report = dict(games=len(games), pairs=PAIRS, wins=scores[1], draws=scores[.5], losses=scores[0],
                  score=mean, paired_bootstrap95=[quantiles[0],quantiles[-1]],
                  paired_hoeffding95=[max(0,mean-radius), min(1,mean+radius)],
                  reasons=dict(Counter(g['reason'] for g in games)))
    for name, on in [('pvs_on', True), ('pvs_off', False)]:
        turns = [t for g in games for ply,t in enumerate(g['trace'], g['opening'])
                 if (ply % 2 == g['side_a']) == on]
        report[name] = dict(depths=dict(Counter(t['depth'] for t in turns)),
                            median_ms=statistics.median(t['us'] for t in turns)/1000,
                            median_nodes=statistics.median(t['nodes'] for t in turns),
                            time_losses=sum(g['reason']=='time' and g['score']==int(not on) for g in games))
    tmp = OUT/'games.tmp'
    tmp.write_bytes(gzip.compress(json.dumps({'250':dict(config=dict(pairs=PAIRS, blocks=blocks),
                    games=games, summary=report)}, separators=(',', ':')).encode(), mtime=0))
    subprocess.run([sys.executable, 'tests/ab_replay.py', tmp], cwd=SNAP, check=True)
    tmp.replace(OUT/'games.json.gz')
    save(OUT/'summary.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--status', action='store_true')
    if parser.parse_args().status:
        if (OUT/'summary.json').exists():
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
