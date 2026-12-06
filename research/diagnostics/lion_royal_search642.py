"""Compare static and two-ply sibling rankings on the disjoint iteration-642 pilot."""
from collections import defaultdict
from contextlib import ExitStack, closing
from itertools import combinations, product
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
import lion_royal642 as trial
from common import save, sha
from move_ranking import INITIAL, Player, ab_player, search, static


def run():
    os.chdir(trial.BUILD)
    task = trial.task
    pilot = task.pilot.OUT
    labels, trajectories = pilot/'labels.json.gz',pilot/'trajectories.json.gz'
    referee = trial.ROOT/'chushogi-gen'
    if sha(referee)!=task.pilot.load(pilot/'config.json')['files']['chushogi-gen']:
        raise ValueError('changed referee')
    if sha(labels)!=task.pilot.load(pilot/'summary.json')['labels_sha256']:
        raise ValueError('changed pilot labels')
    official = task.pilot.load(trial.OUT/'summary.json')
    if sha('./chushogi-ab')!=task.pilot.load(trial.OUT/'config.json')['binaries']['chushogi-ab']:
        raise ValueError('changed search executable')
    rows = task.read_archive(labels)
    games = task.read_archive(trajectories)
    previous = task.read_archive(task.OUT/'labels.json.gz')
    def keys(group):
        return {task.input_key(c['sfen']) for r in group for c in [r,*r['children']]}
    if keys(rows)&keys(previous) or {r['seed'] for r in rows}&{r['seed'] for r in previous}:
        raise ValueError('pilot overlaps the fitting or validation corpus')
    arms = ['control','distance']
    by_game = defaultdict(list)
    hashes = {}
    roots = 0
    with ExitStack() as stack:
        ref = stack.enter_context(closing(Player(str(referee),'')))
        ref.cmd('rules lishogi','ok')
        engines = []
        for arm,seed in product(arms,trial.screen.SEEDS):
            name = f'{arm}-full-{seed}'
            path = trial.RUN/(name+'.nnue')
            hashes[name] = sha(path)
            if hashes[name]!=official['hashes'][name]:
                raise ValueError('changed weights')
            engines.append(ab_player(stack,str(path)))
        for row in rows:
            cs = [c for c in row['children'] if trial.fit.ordinary(c)]
            pairs = []
            for a,b in combinations(cs,2):
                low,high = (a['labels'][k]['points']-b['labels'][k]['points'] for k in ('64','256'))
                if abs(low)>=.01 and high!=0:
                    pairs.append((a['move'],b['move'],high))
            if not pairs:
                continue
            roots += 1
            prefix = 'position sfen '+INITIAL+' moves '+' '.join(games[str(row['seed'])]['moves'][:row['ply']])
            ref.cmd(prefix,'ok')
            if ref.cmd('sfen','sfen')!=row['sfen']:
                raise ValueError('incorrect root history')
            needed = {m for a,b,_ in pairs for m in (a,b)}
            scores = {}
            for c in cs:
                m = c['move']
                if m in needed:
                    position = prefix+' '+m
                    ref.cmd(position,'ok')
                    if ref.cmd('sfen','sfen')!=c['sfen']:
                        raise ValueError('incorrect child history')
                    values = []
                    for engine in engines:
                        raw = -static(engine,c['sfen'])
                        engine.send(position)
                        cp,_ = search(engine,2)
                        values.append([raw,-cp])
                    scores[m] = np.asarray(values).reshape(2,len(trial.screen.SEEDS),2)
            for a,b,high in pairs:
                credit = (1+np.sign((scores[a]-scores[b])*high))/2
                by_game[row['seed']].append(credit)
    n = np.array([len(p) for p in by_game.values()])
    if (roots,len(n),n.sum())!=(133,100,292):
        raise ValueError('inconsistent pilot population')
    sums = np.array([np.sum(p,axis=0) for p in by_game.values()])
    rates = sums.sum(axis=0)/n.sum()
    draws = np.random.default_rng(trial.SEED_BOOT).integers(len(n),size=(10000,len(n)))
    delta = (sums[:,1]-sums[:,0]).mean(axis=1)
    sampled = delta[draws].sum(axis=1)/n[draws].sum(axis=1)[:,None]
    report = dict(roots=roots,games=len(n),pairs=int(n.sum()),sha256=hashes,
                  engine=sha('./chushogi-ab'),referee=sha(referee),labels=sha(labels),trajectories=sha(trajectories),
                  driver=sha(__file__),qdepth=2,pvs=False,bootstrap_seed=trial.SEED_BOOT,bootstrap_samples=10000,
                  experiment=sha(trial.OUT/'summary.json'))
    for i,metric in enumerate(['static','two_child_plies']):
        means = rates[:,:,i].mean(axis=1)
        report[metric] = dict(control=means[0],distance=means[1],difference=means[1]-means[0],
                              game_bootstrap95=np.quantile(sampled[:,i],[.025,.975]).tolist(),
                              rates_by_model=rates[:,:,i].tolist())
    save(trial.OUT/'searched-pilot.json',report)
    print(report['two_child_plies'])


if __name__=='__main__':
    run()
