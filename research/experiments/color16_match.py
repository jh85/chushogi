"""Play the fixed single-thread color16 versus pilot NNUE experiment."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import manifest, save, sha, source_digest, revision

SEED = 535000
PAIRS = 32
CPUS = (0, 2, 4, 6, 8, 10, 12, 14)
CONTROLS = [(24, 10), (250, 40)]
CANDIDATE = 'research/models/color16.nnue'
CONTROL = 'research/models/pilot.nnue'


def load(path):
    return json.loads(path.read_text())


def run_block(directory, lane, ms, grace):
    pairs = PAIRS // len(CPUS)
    args = [sys.executable, 'research/match.py', str(directory),
            '--a', CANDIDATE, '--b', CONTROL, '--cpu', str(CPUS[lane]),
            '--pairs', str(pairs), '--seed', str(SEED + lane * pairs),
            '--qdepth', '2', '--ms', str(ms), '--grace', str(grace)]
    if lane:
        args.append('--all-openings')
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'worker.log').open('a') as log:
        subprocess.run(args, check=True, stdout=log, stderr=subprocess.STDOUT)


def collect(directory):
    blocks, games = [], []
    for lane, cpu in enumerate(CPUS):
        block = directory / f'block-{lane}'
        cfg = load(block/'config.json')
        first_pair = lane * (PAIRS // len(CPUS))
        assert cfg['cpu'] == cpu and cfg['seed'] == SEED + first_pair
        blocks.append(cfg)
        for pair in range(cfg['pairs']):
            for color in (0, 1):
                g = load(block/f'game-{pair:04d}-{color}.json')
                assert (g['pair'], g['side_a']) == (pair, color)
                games.append({**g, 'pair': first_pair + pair, 'cpu': cpu})
    pair_scores = [statistics.mean(g['score'] for g in games[i:i+2])
                   for i in range(0, len(games), 2)]
    assert len(pair_scores) == PAIRS
    score = statistics.mean(pair_scores)
    radius = math.sqrt(math.log(40)/(2*PAIRS))
    counts = Counter(g['score'] for g in games)
    summary = dict(games=len(games), pairs=PAIRS, wins=counts[1], draws=counts[.5],
                   losses=counts[0], score=score, interval95=[max(0,score-radius), min(1,score+radius)],
                   reasons=dict(Counter(g['reason'] for g in games)))
    for who, name in [(True,'color'), (False,'signed')]:
        trace = [t for g in games for i,t in enumerate(g['trace'], g['opening'])
                 if ((i%2 == g['side_a']) == who)]
        summary[name] = dict(median_depth=statistics.median(t['depth'] for t in trace),
                             median_nodes=statistics.median(t['nodes'] for t in trace),
                             time_losses=sum(g['reason']=='time' and (g['score']==0)==who for g in games))
    return dict(config=dict(blocks=blocks, pairs=PAIRS), games=games, summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='resumable run and archive directory')
    root = parser.parse_args().output
    siblings = [Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read_text()
                for c in CPUS]
    if not set(CPUS) <= os.sched_getaffinity(0) or len(set(siblings)) != len(CPUS):
        parser.error('experiment requires logical CPUs 0,2,...,14 on distinct physical cores')
    files = [CANDIDATE, CONTROL, 'chushogi-gen', 'chushogi-ab', 'research/match.py', __file__]
    manifest(root, dict(files={str(p):sha(p) for p in files}, controls=[list(c) for c in CONTROLS],
                        cpus=list(CPUS), pairs=PAIRS, seed=SEED, revision=revision(), source=source_digest()))
    results = {}
    with ThreadPoolExecutor(max_workers=len(CPUS)) as pool:
        for ms, grace in CONTROLS:
            directory = root/str(ms)
            jobs = [pool.submit(run_block, directory/f'block-{i}', i, ms, grace) for i in range(len(CPUS))]
            for job in jobs:
                job.result()
            result = collect(directory)
            archive = root/f'{ms}.json.gz'
            tmp = archive.with_suffix('.tmp')
            tmp.write_bytes(gzip.compress(json.dumps({str(ms):result}, separators=(',',':')).encode(), mtime=0))
            tmp.replace(archive)
            subprocess.run([sys.executable, 'tests/ab_replay.py', str(archive)], check=True)
            results[str(ms)] = result['summary']
            save(root/'results.json', results)
            print(ms, result['summary'], flush=True)


if __name__ == '__main__':
    main()
