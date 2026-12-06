"""Run the fixed, paired 250 ms match between the two sibling-trained NNUE exports."""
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

from teacher_match642 import freeze, load
from common import manifest, revision, save, sha
from match import INITIAL, Player, opening

ROOT = Path(__file__).resolve().parents[2]
NAME = 'ranking-ablation642-250'
RUN = ROOT/'research/runs'/NAME
OUT = ROOT/'research/results'/NAME
SNAP = RUN/'snapshot'
TRAIN = ROOT/'research/results/sibling-train642'
CPUS = tuple(range(4, 16))
PAIRS = 400
FIRST = 1214200
BOOTSTRAP_SEED = 1224200
A = 'value-ranking.nnue'
B = 'value.nnue'
OPTIONS = ['Advance=2','PVS=false']


def freeze_files():
    fit = load(TRAIN/'training/summary.json')
    cfg = load(TRAIN/'config.json')
    files = {name:cfg['label_files'][name] for name in ('chushogi-gen','chushogi-ab','research/match.py','az/eval_match.py')}
    files['tests/ab_replay.py'] = load(TRAIN/'match/config.json')['replay']
    files['research/common.py'] = sha(ROOT/'research/common.py')
    files['Makefile'] = sha(ROOT/'Makefile')
    for model in (A,B):
        files[model] = fit['models'][Path(model).stem]['sha256']
    for name, digest in files.items():
        dest = SNAP/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        source = TRAIN/'training'/name if name in (A,B) else ROOT/name
        freeze(source, dest, digest)
        dest.chmod(0o555 if name.startswith('chushogi-') else 0o444)
    return files


def opening_suite():
    import sibling_train642 as task
    with closing(Player(str(SNAP/'chushogi-gen'),'')) as ref:
        ref.cmd('rules lishogi','ok')
        protected = task.pilot.protected_boards(ref)
        for records in (load(TRAIN/'openings/config.json')['positions'],
                        load(OUT.parent/'sibling-train642-vs-az642/config.json')['openings']):
            protected.update(task.pilot.board_key(r['sfen']) for r in records)
        for directory in (TRAIN,task.pilot.OUT):
            for row in task.read_archive(directory/'labels.json.gz'):
                protected.update(task.pilot.board_key(c['sfen']) for c in [row,*row['children']])
            for game in task.read_archive(directory/'trajectories.json.gz').values():
                ref.cmd('position sfen '+INITIAL+' moves '+' '.join(game['moves'][:10]),'ok')
                protected.add(task.pilot.board_key(ref.cmd('sfen','sfen')))
        for seed in [*range(1074200,1074212),*range(1084200,1084216)]:
            opening(ref,10,seed)
            protected.add(task.pilot.board_key(ref.cmd('sfen','sfen')))
        for group, count in [('train-games',432),('test-games',48)]:
            files = list((ROOT/'research/runs/distill642'/group).glob('*.tsv'))
            if len(files) != count:
                raise ValueError(f'incomplete 642 corpus for {group}')
            for path in files:
                protected.update(task.pilot.board_key(line.split('\t')[0]) for line in path.read_text().splitlines())
        used = {task.input_key(s+' 1') for s in protected}
        suite = []
        for i in range(PAIRS):
            moves, _ = opening(ref,10,FIRST+i)
            sfen = ref.cmd('sfen','sfen')
            key = task.input_key(sfen)
            if key in used:
                raise ValueError(f'opening overlap at seed {FIRST+i}')
            used.add(key)
            suite.append(dict(pair=i,seed=FIRST+i,moves=moves,sfen=sfen))
    return suite


def shards():
    for i,cpu in enumerate(CPUS):
        start = i*PAIRS//len(CPUS)
        count = (i+1)*PAIRS//len(CPUS)-start
        yield cpu, start, count


def play(cpu,start,count):
    directory = RUN/f'cpu{cpu:02d}'
    directory.mkdir(exist_ok=True)
    args = [sys.executable,'research/match.py',directory,'--a',A,'--b',B,'--cpu',cpu,
            '--pairs',count,'--seed',FIRST+start,'--all-openings','--opening',10,'--ms',250,'--grace',40,'--qdepth',2]
    for side in ('--opt-a','--opt-b'):
        for option in OPTIONS:
            args.extend([side,option])
    with (directory/'worker.log').open('a') as log:
        subprocess.run(list(map(str,args)),cwd=SNAP,stdout=log,stderr=subprocess.STDOUT,check=True)


def check_worker(block,cpu,start,count,files):
    expected = dict(cpu=cpu,seed=FIRST+start,pairs=count,a=A,b=B,opening=10,all_openings=True,ms=250,
                    grace=40,qdepth=2,opt_a=OPTIONS,opt_b=OPTIONS,cap=1000,occurrences=4,rules='lishogi',
                    checkpoint=None,threads=1,gpu='none')
    if any(block[k]!=v for k,v in expected.items()):
        raise ValueError(f'settings changed on CPU {cpu}')
    for name,digest in block['files'].items():
        if files[str((SNAP/name).relative_to(SNAP))] != digest:
            raise ValueError(f'frozen file differs on CPU {cpu}: {name}')


def collect(cfg):
    import numpy as np
    from sibling_pilot642 import archive
    games, blocks = [], []
    for cpu,start,count in shards():
        directory = RUN/f'cpu{cpu:02d}'
        block = load(directory/'config.json')
        check_worker(block,cpu,start,count,cfg['files'])
        blocks.append(block)
        for i in range(count):
            moves = cfg['openings'][start+i]['moves']
            for color in (0,1):
                g = load(directory/f'game-{i:04d}-{color}.json')
                if (g['pair'],g['side_a'],g['opening'],g['moves'][:10]) != (i,color,10,moves):
                    raise ValueError(f'game assignment differs for pair {start+i}')
                games.append(dict(g,pair=start+i,cpu=cpu))
    scores = np.array([g['score'] for g in games])
    means = scores.reshape(PAIRS,2).mean(axis=1)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = [rng.choice(means,size=(1000,PAIRS)).mean(axis=1) for _ in range(50)]
    lo,hi = np.quantile(np.concatenate(draws),[.025,.975]).tolist()
    wdl = Counter(scores)
    summary = dict(a=A,b=B,ms=250,pairs=PAIRS,games=len(games),wins=wdl[1],draws=wdl[.5],losses=wdl[0],
                   score=float(means.mean()),paired_bootstrap95=[lo,hi],pair_scores=means.tolist(),
                   reasons=dict(Counter(g['reason'] for g in games)))
    for name,side_a in ((A,True),(B,False)):
        trace = [t for g in games for ply,t in enumerate(g['trace'],g['opening']) if (ply%2==g['side_a'])==side_a]
        summary[name] = dict(decisions=len(trace),median_depth=statistics.median(t['depth'] for t in trace),
                             median_ms=statistics.median(t['us'] for t in trace)/1000,
                             decision_hours=sum(t['us'] for t in trace)/3.6e9,
                             time_losses=sum(g['reason']=='time' and g['score']==int(not side_a) for g in games))
    tmp = OUT/'pending-games.gz'
    archive(tmp,{'250':dict(config=dict(pairs=PAIRS,blocks=blocks),games=games,summary=summary)})
    subprocess.run([sys.executable,'tests/ab_replay.py',str(tmp)],cwd=SNAP,check=True)
    tmp.replace(OUT/'games.json.gz')
    conclusion = ('The interval favors value plus ranking.' if lo>.5 else 'The interval favors value only.' if hi<.5
                  else 'The interval includes 50%, leaving the playing-strength ordering unresolved.')
    report = (f'# Value plus ranking against value only\n\nAt 250 ms per move the value-plus-ranking NNUE '
              f'won {wdl[1]}, drew {wdl[.5]} and lost {wdl[0]}. Its score over {PAIRS} fresh color-reversed '
              f'openings was {summary["score"]:.1%} (paired bootstrap 95% interval {lo:.1%}–{hi:.1%}). '
              f'{conclusion} All {len(games)} games passed referee replay. Both players used identical '
              'single-threaded alpha-beta search on the Ryzen 9 9955HX under lishogi rules.\n')
    (OUT/'REPORT.md').write_text(report)
    save(OUT/'summary.json',summary)
    print(report,flush=True)


def status():
    if (OUT/'summary.json').exists():
        return (OUT/'REPORT.md').read_text().strip()
    return f'{len(list(RUN.glob("cpu*/game-*.json")))}/{2*PAIRS} scored games saved'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--status',action='store_true')
    if parser.parse_args().status:
        print(status())
        return
    os.chdir(ROOT)
    siblings = {Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list').read_text() for cpu in CPUS}
    if not set(CPUS)<=os.sched_getaffinity(0) or len(siblings)!=len(CPUS):
        raise ValueError('expected independent physical cores 4–15')
    if os.nice(0)<10:
        os.nice(10-os.nice(0))
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'match.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        files = freeze_files()
        cfg = dict(a=A,b=B,driver=sha(__file__),revision=revision(),files=files,fit=sha(TRAIN/'training/summary.json'),
                   openings=opening_suite(),first_seed=FIRST,rules='lishogi',cap=1000,occurrences=4,pairs=PAIRS,
                   ms=250,grace_ms=40,qdepth=2,advance=2,pvs=False,fast_q_leaf=False,threads=1,gpu='none',
                   cpus=list(CPUS),nice=os.nice(0),early_stop=False,bootstrap_seed=BOOTSTRAP_SEED,
                   bootstrap_samples=50000,score='value-ranking wins + half draws; 95% percentile bootstrap on opening pairs')
        manifest(OUT,cfg)
        print(datetime.now().astimezone().isoformat(),f'{PAIRS} openings frozen. Starting {len(CPUS)} lanes.',flush=True)
        with ThreadPoolExecutor(len(CPUS)) as pool:
            pending = {pool.submit(play,*job) for job in shards()}
            while pending:
                done,pending = wait(pending,timeout=60)
                for f in done:
                    f.result()
                print(datetime.now().astimezone().isoformat(),status(),flush=True)
        collect(cfg)


if __name__=='__main__':
    main()
