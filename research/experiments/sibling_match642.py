"""Play and replay the selected residual export against the incumbent at 250 ms."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
import subprocess
import sys

import numpy as np

import sibling_train642 as task
from common import manifest, save, sha

RUN = task.RUN/'match'
OUT = task.OUT/'match'
BOOTSTRAP_SEED = 1174200


def play_lane(job):
    lane, cpu, contender = job
    n = task.PAIRS // len(task.CPUS)
    dest = RUN/f'cpu{cpu}'
    dest.mkdir(exist_ok=True)
    args = [sys.executable, 'research/match.py', dest, '--a', contender, '--b', task.pilot.NET,
            '--cpu', cpu, '--pairs', n, '--all-openings', '--seed', task.MATCH_SEED+lane*n,
            '--opening', 10, '--ms', 250, '--grace', 40, '--qdepth', 2]
    with (dest/'worker.log').open('a') as log:
        subprocess.run([str(x) for x in args], check=True, stdout=log, stderr=subprocess.STDOUT)


def main():
    os.chdir(task.ROOT)
    RUN.mkdir(exist_ok=True)
    with (RUN/'match.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit = task.OUT/'training'
        report = task.pilot.load(fit/'summary.json')
        selected = report['selected']
        contender = fit/(selected+'.nnue')
        cfg = task.pilot.load(task.OUT/'config.json')
        if sha(contender) != report['models'][selected]['sha256'] or sha(task.pilot.NET) != cfg['incumbent']:
            raise ValueError('export differs from held-out comparison')
        for name in ['chushogi-ab','chushogi-gen','research/match.py','az/eval_match.py']:
            if sha(name) != cfg['label_files'][name]:
                raise ValueError(f'{name} changed since labeling')
        openings = task.pilot.load(task.OUT/'openings/config.json')['positions']
        if len(openings)!=task.PAIRS or task.PAIRS % len(task.CPUS):
            raise ValueError('unexpected opening suite or shard size')
        manifest(OUT, dict(selected=selected, contender=sha(contender), incumbent=cfg['incumbent'],
                           fit_report=sha(fit/'summary.json'), source=sha(__file__), replay=sha('tests/ab_replay.py'),
                           first_seed=task.MATCH_SEED, openings=sha(task.OUT/'openings/config.json'), pairs=task.PAIRS,
                           rules='lishogi', cap=1000, repetitions=4, ms=250, grace_ms=40,
                           cpus=list(task.CPUS), threads=1, gpu='none', qdepth=2, pvs=False,
                           fast_q_leaf=False, bootstrap_seed=BOOTSTRAP_SEED, resamples=50000))
        with ThreadPoolExecutor(len(task.CPUS)) as workers:
            list(workers.map(play_lane, [(i,c,contender) for i,c in enumerate(task.CPUS)]))
        games = []
        blocks = []
        size = task.PAIRS // len(task.CPUS)
        for i,cpu in enumerate(task.CPUS):
            dest = RUN/f'cpu{cpu}'
            block = task.pilot.load(dest/'config.json')
            blocks.append(block)
            if (block['files'][str(contender)],block['files'][str(task.pilot.NET)]) != (sha(contender),cfg['incumbent']):
                raise ValueError('worker evaluated unexpected networks')
            for j in range(size):
                pair = i*size+j
                for color in (0,1):
                    game = task.pilot.load(dest/f'game-{j:04d}-{color}.json')
                    if (game['pair'],game['side_a'],game['opening'],game['moves'][:10]) != (j,color,10,openings[pair]['moves']):
                        raise ValueError('worker game does not match reserved opening')
                    games.append(dict(game,pair=pair,cpu=cpu))
        scores = np.array([g['score'] for g in games])
        means = scores.reshape(-1,2).mean(axis=1)
        draws = np.random.default_rng(BOOTSTRAP_SEED).choice(means,size=(50000,len(means))).mean(axis=1)
        interval = np.quantile(draws,[.025,.975]).tolist()
        mean = float(means.mean())
        summary = dict(selected=selected, pairs=len(means), games=len(games), wins=int((scores==1).sum()),
                       draws=int((scores==.5).sum()), losses=int((scores==0).sum()), score=mean,
                       paired_bootstrap95=interval, reasons=dict(Counter(g['reason'] for g in games)))
        temp = OUT/'pending-games.gz'
        task.pilot.archive(temp, {'250':dict(config=dict(pairs=task.PAIRS,blocks=blocks), games=games,summary=summary)})
        subprocess.run([sys.executable,'tests/ab_replay.py',str(temp)],check=True)
        temp.replace(OUT/'games.json.gz')
        save(OUT/'summary.json',summary)
        conclusion = ('The candidate scored higher' if interval[0] > .5 else
                      'The incumbent scored higher' if interval[1] < .5 else
                      'The paired interval includes 50%, leaving the playing-strength ordering unresolved')
        lines = ['# Trained residual against the incumbent', '',
                 f'The {selected} export won {summary["wins"]}, drew {summary["draws"]}, and lost {summary["losses"]} '
                 f'against material-prior 642 on {task.PAIRS} fresh color-reversed openings. Its score was {mean:.1%} '
                 f'with a paired 95% bootstrap interval of {interval[0]:.1%}–{interval[1]:.1%}. '
                 f'{conclusion} at 250 ms per move under lishogi rules on the Ryzen 9 9955HX.', '',
                 '| Export | Held-out move ordering | Mean expected-points error |', '|---|---:|---:|']
        lines.extend(f'| {name} | {m["agreement"]:.1%} | {100*m["value_mae_points"]:.2f} percentage points |'
                     for name,m in report['models'].items())
        lines += ['', 'All games replayed against the referee. Each player used one CPU thread, QDepth 2, '
                  'PVS off and FastQLeaf off. The teacher supplied the training labels. Both match players used alpha-beta.']
        (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
        print(summary,flush=True)


if __name__ == '__main__':
    main()
