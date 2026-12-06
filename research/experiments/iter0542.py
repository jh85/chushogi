"""Reproduce the fixed 32-opening-pair CPU matches against iter_0542."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import manifest, save, sha, source_digest, revision

CHECKPOINT = '8a5025af08251c6498f51e9b859796e7fe2cb429868157018b52cc022f2c494f'
NNUE = 'research/models/pilot.nnue'
NET_HASH = '8c3c3ab596ada828935c7817676c6134890b448f000f8221411799f8d23b87bb'
CPUS = (0, 2, 4, 6, 8, 10, 12, 14)
PAIRS = 32
SEED = 95000
CELLS = [('nnue', 250), ('nnue', 1000), ('handcrafted', 250), ('handcrafted', 1000)]
ROOT = Path('research/runs/iter0542')
SNAPSHOT = ROOT / 'iter_0542.pt'


def load(path):
    return json.loads(path.read_text())


def write_report(prefix, evaluator, ms):
    blocks, games = [], []
    for lane in range(len(CPUS)):
        directory = ROOT / prefix / f'block-{lane:02d}'
        cfg = load(directory / 'config.json')
        first = lane * (PAIRS // len(CPUS))
        if cfg['seed'] != SEED + first or cfg['cpu'] != CPUS[lane]:
            raise ValueError(f'block assignment mismatch in {directory}')
        blocks.append(cfg)
        for index in range(cfg['pairs']):
            for color in (0, 1):
                g = load(directory / f'game-{index:04d}-{color}.json')
                if (g['pair'], g['side_a']) != (index, color):
                    raise ValueError(f'game assignment mismatch in {directory}')
                games.append({**g, 'pair':first+index, 'cpu':CPUS[lane]})
    scores = [g['score'] for g in games]
    mean = statistics.mean(scores)
    radius = math.sqrt(math.log(40)/(2*PAIRS))
    reasons = Counter(g['reason'] for g in games)
    diag = {}
    for side in ('a','b'):
        traces = [stat for g in games for i,stat in enumerate(g['trace'], g['opening'])
                  if (i%2 == g['side_a']) == (side=='a')]
        diag[side] = dict(decisions=len(traces), median_nodes=statistics.median(t['nodes'] for t in traces if 'nodes' in t),
                          median_ms=statistics.median(t['us']/1000 for t in traces),
                          depth_histogram=dict(Counter(t['depth'] for t in traces if 'depth' in t)),
                          think_seconds=sum(t['us'] for t in traces)/1e6)
    summary = dict(player_a=evaluator, player_b='iter_0542', ms=ms, pairs=PAIRS, games=len(games),
                   wins=scores.count(1), draws=scores.count(.5), losses=scores.count(0),
                   score=mean, interval95=[max(0,mean-radius),min(1,mean+radius)], reasons=dict(reasons),
                   time_losses_a=sum(g['reason']=='time' and g['score']==0 for g in games),
                   time_losses_b=sum(g['reason']=='time' and g['score']==1 for g in games),
                   diagnostics=diag, mean_plies=statistics.mean(len(g['moves']) for g in games))
    out = Path('research/results/iter0542')
    out.mkdir(exist_ok=True, parents=True)
    record = {prefix:dict(config=dict(pairs=PAIRS, rules='lishogi', checkpoint=CHECKPOINT,
                                      blocks=blocks), games=games, summary=summary)}
    archive = out / (prefix+'.json.gz')
    tmp = archive.with_suffix('.tmp')
    tmp.write_bytes(gzip.compress(json.dumps(record,separators=(',',':')).encode(),mtime=0))
    tmp.replace(archive)
    subprocess.run([sys.executable,'tests/ab_replay.py',str(archive)],check=True)
    save(out/(prefix+'.json'),summary)
    return summary


def run_block(lane, evaluator, ms):
    cpu = CPUS[lane]
    count = PAIRS//len(CPUS)
    directory = ROOT / f'{evaluator}-{ms}' / f'block-{lane:02d}'
    args = [sys.executable,'research/match.py',str(directory),
            '--a',NNUE if evaluator=='nnue' else 'handcrafted','--b','az',
            '--checkpoint',str(SNAPSHOT),'--pairs',str(count),'--seed',str(SEED+lane*count),
            '--cpu',str(cpu),'--qdepth','2','--ms',str(ms),'--grace','40',
            '--az-sims','1000000','--az-batch','1','--az-mate-nodes','5000',
            '--az-probe-depth','3','--az-probe-nodes','2000']
    if lane:
        args.append('--all-openings')
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/'worker.log').open('a') as log:
        subprocess.run(['taskset','-c',str(cpu),*args],stdout=log,stderr=subprocess.STDOUT,check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    args = parser.parse_args()
    if sha(args.checkpoint)!=CHECKPOINT or sha(NNUE)!=NET_HASH:
        parser.error('network digest differs from the frozen design')
    if not set(CPUS)<=os.sched_getaffinity(0):
        parser.error('the fixed design requires logical CPUs 0,2,...,14')
    siblings = [Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list').read_text().strip()
                for cpu in CPUS]
    if len(set(siblings))!=len(CPUS):
        parser.error('the selected CPUs must be on distinct physical cores')
    ROOT.mkdir(exist_ok=True,parents=True)
    if not SNAPSHOT.exists():
        tmp=SNAPSHOT.with_suffix('.tmp')
        shutil.copyfile(args.checkpoint,tmp)
        if sha(tmp)!=CHECKPOINT:
            raise ValueError('checkpoint changed during copy')
        tmp.replace(SNAPSHOT)
    if sha(SNAPSHOT)!=CHECKPOINT:
        parser.error('local snapshot has unexpected digest')
    manifest(ROOT/'design',dict(checkpoint=CHECKPOINT, nnue=NET_HASH, cpus=list(CPUS), pairs=PAIRS,
                                seed=SEED, cells=[list(c) for c in CELLS], source_revision=revision(),
                                source_digest=source_digest(), driver_sha256=sha(__file__),
                                engines={f:sha(f) for f in ('chushogi-ab','chushogi-az','chushogi-gen')},
                                pytorch_threads=1, gpu='none', grace_ms=40, opening_plies=10,
                                policy='one initial pair and 31 color-reversed seeded openings per cell',
                                ci='fixed-sample paired Hoeffding, individual 95% per cell'))
    with ThreadPoolExecutor(max_workers=len(CPUS)) as pool:
        for evaluator,ms in CELLS:
            print(f'{time.ctime()} starting {evaluator} {ms} ms',flush=True)
            list(pool.map(lambda lane:run_block(lane,evaluator,ms),range(len(CPUS))))
            report=write_report(f'{evaluator}-{ms}',evaluator,ms)
            print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
