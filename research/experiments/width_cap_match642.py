"""Play the fixed 250 ms match between the selected width/cap export and the incumbent."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing
from datetime import datetime
import fcntl
import os
from pathlib import Path
import statistics
import subprocess
import sys

import ranking_ablation642 as previous
from common import manifest, revision, save, sha
from match import INITIAL, Player, opening
from teacher_match642 import freeze, load

ROOT = previous.ROOT
FIT = ROOT/'research/results/width-cap642'
OUT = FIT/'match'
RUN = ROOT/'research/runs/width-cap642/match'
SNAP = RUN/'snapshot'
A, B = 'challenger.nnue', 'incumbent.nnue'
OPTIONS = ['Advance=2','PVS=false']


def snapshot(selected, result):
    prev = load(previous.OUT/'config.json')
    files = {k:v for k,v in prev['files'].items() if not k.endswith('.nnue')}
    files[A] = result['models'][selected]['sha256']
    files[B] = result['models']['incumbent']['sha256']
    models = {A:FIT/(selected+'.nnue'), B:previous.TRAIN/'training/value-ranking.nnue'}
    for name, digest in files.items():
        dest = SNAP/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        freeze(models.get(name, ROOT/name), dest, digest)
        dest.chmod(0o555 if name.startswith('chushogi-') else 0o444)
    return files


def opening_suite(first, pairs):
    import sibling_train642 as task
    with closing(Player(str(SNAP/'chushogi-gen'), '')) as ref:
        ref.cmd('rules lishogi','ok')
        protected = task.pilot.protected_boards(ref)
        for path, key in [(task.OUT/'openings/config.json','positions'),
                          (previous.OUT/'config.json','openings'),
                          (FIT.parent/'sibling-train642-vs-az642/config.json','openings')]:
            protected.update(task.pilot.board_key(o['sfen']) for o in load(path)[key])
        for directory in (task.OUT, task.pilot.OUT):
            for r in task.read_archive(directory/'labels.json.gz'):
                protected.update(task.pilot.board_key(c['sfen']) for c in [r,*r['children']])
            for g in task.read_archive(directory/'trajectories.json.gz').values():
                ref.cmd('position sfen '+INITIAL+' moves '+' '.join(g['moves'][:10]),'ok')
                protected.add(task.pilot.board_key(ref.cmd('sfen','sfen')))
        for seed in [*range(1074200,1074212),*range(1084200,1084216)]:
            opening(ref,10,seed)
            protected.add(task.pilot.board_key(ref.cmd('sfen','sfen')))
        for directory, count in [('train-games',432),('test-games',48)]:
            paths = list((ROOT/'research/runs/distill642'/directory).glob('*.tsv'))
            if len(paths) != count:
                raise ValueError('missing distillation corpus')
            for p in paths:
                protected.update(task.pilot.board_key(line.split('\t')[0]) for line in p.read_text().splitlines())
        used = {task.input_key(s+' 1') for s in protected}
        suite = []
        for i in range(pairs):
            moves, _ = opening(ref,10,first+i)
            sfen = ref.cmd('sfen','sfen')
            key = task.input_key(sfen)
            if key in used:
                raise ValueError(f'overlapping opening at {first+i}')
            used.add(key)
            suite.append(dict(pair=i, seed=first+i, moves=moves, sfen=sfen))
    return suite


def play(cfg, cpu, start, count):
    directory = RUN/f'cpu{cpu:02d}'
    directory.mkdir(exist_ok=True)
    args = [sys.executable,'research/match.py',directory,'--a',A,'--b',B,'--cpu',cpu,
            '--seed',cfg['first_seed']+start,'--pairs',count,'--all-openings','--opening',10,
            '--ms',cfg['ms'],'--qdepth',cfg['qdepth'],'--grace',cfg['grace_ms']]
    for side in ('--opt-a','--opt-b'):
        for opt in OPTIONS:
            args.extend([side,opt])
    with (directory/'worker.log').open('a') as log:
        subprocess.run(list(map(str,args)), cwd=SNAP, stdout=log, stderr=subprocess.STDOUT, check=True)


def collect(cfg):
    import numpy as np
    from sibling_pilot642 import archive
    games, blocks = [], []
    for cpu, start, count in previous.shards():
        directory = RUN/f'cpu{cpu:02d}'
        block = load(directory/'config.json')
        expected = dict(cpu=cpu, seed=cfg['first_seed']+start, pairs=count, a=A, b=B, ms=cfg['ms'],
                        grace=cfg['grace_ms'], opening=10, all_openings=True, rules='lishogi', occurrences=4,
                        cap=1000, qdepth=2, opt_a=OPTIONS, opt_b=OPTIONS, gpu='none', threads=1, checkpoint=None)
        if any(block[k] != v for k,v in expected.items()):
            raise ValueError(f'wrong settings on CPU {cpu}')
        for path, digest in block['files'].items():
            if cfg['files'][str((SNAP/path).relative_to(SNAP))] != digest:
                raise ValueError(f'file changed on CPU {cpu}')
        blocks.append(block)
        for i in range(count):
            history = cfg['openings'][start+i]['moves']
            for side in (0,1):
                g = load(directory/f'game-{i:04d}-{side}.json')
                if (g['pair'],g['side_a'],g['opening'],g['moves'][:10]) != (i,side,10,history):
                    raise ValueError(f'incorrect opening/color for pair {start+i}')
                games.append(dict(g,pair=start+i,cpu=cpu))
    scores = [g['score'] for g in games]
    pairs = cfg['pairs']
    means = np.array(scores).reshape(pairs,2).mean(axis=1)
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    samples = [rng.choice(means,(1000,pairs)).mean(axis=1) for _ in range(cfg['bootstrap_samples']//1000)]
    lo, hi = np.quantile(np.concatenate(samples),[.025,.975]).tolist()
    summary = dict(challenger=cfg['selected'], incumbent='value-ranking', games=len(games), pairs=pairs,
                   ms=cfg['ms'], wins=scores.count(1), draws=scores.count(.5), losses=scores.count(0),
                   score=float(means.mean()), paired_bootstrap95=[lo,hi], pair_scores=means.tolist(),
                   reasons=dict(Counter(g['reason'] for g in games)))
    for side, name in [(True,'challenger_diagnostics'), (False,'incumbent_diagnostics')]:
        trace = [t for g in games for ply,t in enumerate(g['trace'],g['opening']) if (ply%2==g['side_a'])==side]
        micros = sum(t['us'] for t in trace)
        summary[name] = dict(decisions=len(trace), median_depth=statistics.median(t['depth'] for t in trace),
                             depth_counts=dict(Counter(t['depth'] for t in trace)), decision_hours=micros/3.6e9,
                             nodes_per_second=sum(t['nodes'] for t in trace)*1e6/micros,
                             time_losses=sum(g['reason']=='time' and g['score']==int(not side) for g in games))
    pending = OUT/'pending-games.gz'
    archive(pending,{'250':dict(config=dict(pairs=pairs,blocks=blocks),games=games,summary=summary)})
    subprocess.run([sys.executable,'tests/ab_replay.py',str(pending)],cwd=SNAP,check=True)
    pending.replace(OUT/'games.json.gz')
    conclusion = ('The interval favors the challenger.' if lo>.5 else 'The interval favors the incumbent.' if hi<.5
                  else 'The interval includes 50%, so the playing-strength ordering is unresolved.')
    report = (f'# Width and cap playing test\n\nThe selected {cfg["selected"]} challenger won {summary["wins"]}, '
              f'drew {summary["draws"]} and lost {summary["losses"]} against the frozen value-plus-ranking incumbent. '
              f'It scored {summary["score"]:.2%} across {pairs} fresh color-reversed openings '
              f'(paired bootstrap 95% interval {lo:.2%}–{hi:.2%}). {conclusion} All {len(games)} games passed '
              'independent referee replay. Each engine used one Ryzen 9 9955HX core, 250 ms per move, '
              'lishogi rules and identical conservative alpha-beta settings.\n')
    summary['games_sha256'] = sha(OUT/'games.json.gz')
    (OUT/'REPORT.md').write_text(report)
    save(OUT/'summary.json',summary)
    print(report,flush=True)


def status():
    if (OUT/'summary.json').exists():
        return (OUT/'REPORT.md').read_text().strip()
    return f'{len(list(RUN.glob("cpu*/game-*.json")))}/{previous.PAIRS*2} scored games saved'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--status',action='store_true')
    if p.parse_args().status:
        print(status())
        return
    os.chdir(ROOT)
    cpus = previous.CPUS
    if not set(cpus)<=os.sched_getaffinity(0) or len({Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read_text() for c in cpus})!=len(cpus):
        raise ValueError('expected 12 independent physical cores')
    if os.nice(0)<10:
        os.nice(10-os.nice(0))
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'match.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result = load(FIT/'summary.json')
        protocol = load(FIT/'config.json')['match']
        if protocol['pairs'] != previous.PAIRS:
            raise ValueError('shards differ from preregistered match')
        selected = result['selected']
        files = snapshot(selected,result)
        settings = dict(first_seed=protocol['first_seed'], **{k:v for k,v in protocol.items() if k!='first_seed'})
        cfg = dict(**settings, grace_ms=40, selected=selected, fit=sha(FIT/'summary.json'), driver=sha(__file__),
                   shards_driver=sha(previous.__file__), revision=revision(), files=files, rules='lishogi', cap=1000,
                   occurrences=4, fast_q_leaf=False, cpus=list(cpus), nice=os.nice(0), threads=1, gpu='none',
                   openings=opening_suite(protocol['first_seed'],protocol['pairs']))
        manifest(OUT,cfg)
        print(datetime.now().astimezone().isoformat(),'Frozen openings and networks.',flush=True)
        with ThreadPoolExecutor(len(cpus)) as pool:
            pending = {pool.submit(play,cfg,*job) for job in previous.shards()}
            while pending:
                done,pending = wait(pending,timeout=60)
                for job in done:
                    job.result()
                print(datetime.now().astimezone().isoformat(),status(),flush=True)
        collect(cfg)


if __name__=='__main__':
    main()
