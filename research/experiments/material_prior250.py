"""Run or resume the fixed 250 ms material-prior versus handcrafted match."""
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
import random
import shutil
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'research'))
from common import manifest, revision, save, sha
from match import INITIAL, Player, opening

RUN = ROOT / 'research/runs/material-prior642-250'
SNAP = RUN / 'snapshot'
OUT = ROOT / 'research/results/material-prior642-250'
PILOT = Path('research/results/material-prior642')
CPUS = tuple(range(4, 16))
PAIRS = 240
FIRST = 1094200
BOOTSTRAP_SEED = 20261124
RESAMPLES = 50000


def read(path):
    return json.loads(path.read_text())


def snapshot():
    old = read(PILOT / 'config.json')['files']
    candidate = PILOT / 'candidate.nnue'
    binaries = ('chushogi-ab', 'chushogi-gen')
    sources = (*binaries,'Makefile','research/common.py','research/match.py','az/eval_match.py','tests/ab_replay.py')
    files = {name:Path(name) for name in sources}
    files['candidate.nnue'] = candidate
    hashes = {}
    for name, src in files.items():
        digest = sha(src)
        if (name in binaries or src == candidate) and digest != old[str(src)]:
            raise ValueError(f'{src} differs from the frozen pilot')
        dest = SNAP / name
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix('.tmp')
            shutil.copyfile(src, tmp)
            tmp.chmod(0o555 if name in binaries else 0o444)
            tmp.replace(dest)
        if sha(dest) != digest:
            raise ValueError(f'snapshot mismatch for {src}')
        hashes[name] = digest
    return hashes


def opening_suite():
    known = {p['sfen'].rsplit(' ',1)[0] for p in read(Path('research/results/teacher-match642/config.json'))['openings']}
    histories = list(read(Path('research/results/move-ranking642/config.json'))['trajectories'].values())
    for archive, cell in [('games.json.gz','handcrafted'), ('games-24.json.gz','24')]:
        with gzip.open(PILOT/archive,'rt') as f:
            histories.extend(g['moves'] for g in json.load(f)[cell]['games'][::2])
    with closing(Player(str(SNAP/'chushogi-gen'), '')) as ref:
        ref.cmd('rules lishogi','ok')
        for moves in histories:
            ref.cmd('position sfen ' + INITIAL + ' moves ' + ' '.join(moves[:10]), 'ok')
            known.add(ref.cmd('sfen','sfen').rsplit(' ',1)[0])
        for seeds in (range(864200,864680),range(894200,894216),range(95001,95032)):
            for seed in seeds:
                opening(ref,10,seed)
                known.add(ref.cmd('sfen','sfen').rsplit(' ',1)[0])
        suite = []
        for seed in range(FIRST,FIRST+PAIRS):
            moves,_ = opening(ref,10,seed)
            sfen = ref.cmd('sfen','sfen')
            key = sfen.rsplit(' ',1)[0]
            if key in known:
                raise ValueError(f'duplicate opening board for seed {seed}')
            known.add(key)
            suite.append(dict(seed=seed, moves=moves, sfen=sfen))
        return suite


def block(lane):
    cpu = CPUS[lane]
    n = PAIRS // len(CPUS)
    directory = RUN / f'cpu{cpu:02d}'
    directory.mkdir(exist_ok=True)
    args = [sys.executable,'research/match.py',directory,'--a','candidate.nnue','--b','handcrafted',
            '--cpu',cpu,'--pairs',n,'--all-openings','--seed',FIRST+lane*n,'--opening',10,
            '--ms',250,'--grace',40,'--qdepth',2]
    with (directory / 'worker.log').open('a') as log:
        subprocess.run(list(map(str,args)),cwd=SNAP,stdout=log,stderr=subprocess.STDOUT,check=True)


def collect(config):
    blocks, games = [], []
    n = PAIRS // len(CPUS)
    for lane,cpu in enumerate(CPUS):
        d = RUN / f'cpu{cpu:02d}'
        cfg = read(d / 'config.json')
        expected = dict(cpu=cpu,pairs=n,seed=FIRST+lane*n,ms=250,grace=40,qdepth=2,
                        a='candidate.nnue',b='handcrafted',rules='lishogi',occurrences=4,cap=1000)
        assert all(cfg[k]==v for k,v in expected.items())
        for k in ('candidate.nnue','chushogi-ab','chushogi-gen','research/match.py'):
            saved = cfg['files'].get(k, cfg['files'].get(str(SNAP/k)))
            if saved != config['files'][k]:
                raise ValueError(f'worker {cpu} used a different {k}')
        blocks.append(cfg)
        for i in range(n):
            pair = lane*n+i
            for color in (0,1):
                g = read(d/f'game-{i:04d}-{color}.json')
                assert (g['pair'],g['side_a'],g['opening'])==(i,color,10)
                assert g['moves'][:10]==config['openings'][pair]['moves']
                games.append({**g,'pair':pair,'cpu':cpu})
    pairs = [(a['score']+b['score'])/2 for a,b in zip(games[::2],games[1::2])]
    mean = statistics.mean(pairs)
    rng = random.Random(BOOTSTRAP_SEED)
    draws = [sum(rng.choices(pairs,k=PAIRS))/PAIRS for _ in range(RESAMPLES)]
    quantiles = statistics.quantiles(draws,n=40,method='inclusive')
    radius = math.sqrt(math.log(40)/(2*PAIRS))
    scores = Counter(g['score'] for g in games)
    report = dict(pairs=PAIRS,games=len(games),wins=scores[1],draws=scores[.5],losses=scores[0],
                  score=mean,paired_bootstrap95=[quantiles[0],quantiles[-1]],
                  paired_hoeffding95=[max(0,mean-radius),min(1,mean+radius)],
                  pair_scores=pairs,reasons=dict(Counter(g['reason'] for g in games)))
    for name, side_a in [('candidate',True),('handcrafted',False)]:
        trace = [t for g in games for i,t in enumerate(g['trace'],g['opening'])
                 if ((i%2==g['side_a'])==side_a)]
        report[name]=dict(decisions=len(trace),median_ms=statistics.median(t['us'] for t in trace)/1000,
                          median_depth=statistics.median(t['depth'] for t in trace),
                          median_nodes=statistics.median(t['nodes'] for t in trace),
                          decision_hours=sum(t['us'] for t in trace)/3.6e9,
                          time_losses=sum(g['reason']=='time' and g['score']==int(not side_a) for g in games))
    record = dict(config=dict(pairs=PAIRS,blocks=blocks),games=games,summary=report)
    tmp = OUT/'games.tmp'
    tmp.write_bytes(gzip.compress(json.dumps({'250':record},separators=(',',':')).encode(),mtime=0))
    subprocess.run([sys.executable,'tests/ab_replay.py',str(tmp)],cwd=SNAP,check=True)
    tmp.replace(OUT/'games.json.gz')
    save(OUT/'summary.json',report)
    lo,hi = report['paired_bootstrap95']
    conservative_lo,conservative_hi = report['paired_hoeffding95']
    (OUT/'REPORT.md').write_text(
        f"# Material-prior NNUE against handcrafted alpha-beta at 250 ms\n\n"
        f"The candidate won {scores[1]} games, drew {scores[.5]} and lost {scores[0]}. "
        f"Its score was {mean:.1%} over {PAIRS} color-reversed openings. "
        f"The primary paired bootstrap 95% interval was {lo:.1%}–{hi:.1%}. "
        f"The paired Hoeffding interval was {conservative_lo:.1%}–{conservative_hi:.1%}.\n\n"
        f"The referee replayed all {len(games)} games. The candidate lost {report['candidate']['time_losses']} "
        f"games on time and the handcrafted player lost {report['handcrafted']['time_losses']} on time. "
        f"[Design](../../experiments/material-prior250.md) · [Diagnostics](summary.json) · [Games](games.json.gz)\n"
    )
    print(f"Verified {len(games)} games. Candidate W/D/L {scores[1]}/{scores[.5]}/{scores[0]}.",flush=True)


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--status', action='store_true', help='show current progress and exit')
    if parser.parse_args().status:
        report = OUT/'summary.json'
        if report.is_file():
            result = read(report)
            print(f"Replay verified. Candidate {result['wins']} wins, {result['draws']} draws, {result['losses']} losses.")
        else:
            print(f"{len(list(RUN.glob('cpu*/game-*.json')))} of {2*PAIRS} games saved.")
        return
    if not set(CPUS) <= os.sched_getaffinity(0) or PAIRS % len(CPUS):
        raise ValueError('the fixed design requires twelve workers on CPUs 4–15')
    cores = {Path(f'/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list').read_text() for i in CPUS}
    if len(cores) != len(CPUS):
        raise ValueError('each worker requires a distinct physical core')
    if os.nice(0)<10:
        os.nice(10-os.nice(0))
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        files = snapshot()
        config = dict(revision=revision(),files=files,driver=sha(__file__),openings=opening_suite(),
                      rules='lishogi',occurrences=4,cap=1000,ms=250,grace_ms=40,cpus=list(CPUS),
                      nice=os.nice(0),threads=1,gpu='none',pvs=False,advance=2,qdepth=2,
                      candidate='material prior 642',opponent='handcrafted',pairs=PAIRS,
                      no_early_stop=True,bootstrap_seed=BOOTSTRAP_SEED,bootstrap_samples=RESAMPLES,
                      primary_interval='two-sided 95% percentile bootstrap on complete opening-pair scores',
                      sensitivity_interval='two-sided 95% paired Hoeffding')
        manifest(OUT, config)
        print(datetime.now(timezone.utc).isoformat(),f'{PAIRS} opening pairs fixed; launching {len(CPUS)} lanes.',flush=True)
        with ThreadPoolExecutor(len(CPUS)) as pool:
            pending = {pool.submit(block,lane) for lane in range(len(CPUS))}
            while pending:
                done,pending = wait(pending,timeout=60)
                for future in done:
                    future.result()
                count = len(list(RUN.glob('cpu*/game-*.json')))
                print(datetime.now(timezone.utc).isoformat(),f'{count}/{2*PAIRS} games saved.',flush=True)
        collect(config)


if __name__ == '__main__':
    main()
