"""Compare both 16-unit architectures before and after adding the encounter labels."""
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import combinations
import os
from pathlib import Path
import time
import numpy as np
import torch

import lion_royal642 as trial
import lion_encounters642 as exp
from lion_royal_ablation642 import child_scores
from common import manifest, save, sha

NAMES = ['old_control','old_distance','new_control','new_distance']
CONTRASTS = [('new_distance','new_control'),('old_distance','old_control'),
             ('new_control','old_control'),('new_distance','old_distance')]
SEEDS = list(trial.screen.SEEDS)
MODELS = exp.OUT/'models'


def searched(paths, rows):
    output = {name:np.empty((len(rows),3),dtype=int) for name in paths}
    with ExitStack() as stack:
        engines = {name:trial.task.pilot.ab_player(stack,str(path)) for name,path in paths.items()}
        for i,r in enumerate(rows):
            prefix = 'position startpos moves '+' '.join(r['moves'])+' '
            for j,c in enumerate(r['children']):
                for name,engine in engines.items():
                    if c['terminal_points'] is not None:
                        cp = round(30000*(2*c['terminal_points']-1))
                    else:
                        engine.send(prefix+c['move'])
                        value,_ = trial.task.pilot.search(engine,2)
                        cp = -value
                    output[name][i,j] = cp
    return output


def summarize(rows, values, masks, temperature):
    # Aggregate per source game first. Multiple roots from one broad game stay together.
    groups = defaultdict(lambda:np.zeros((len(NAMES),len(SEEDS),8)))
    tags, unique = Counter(), Counter()
    for i in masks:
        r = rows[i]
        by_fit = groups[r['seed']]
        valid = [j for j,c in enumerate(r['children']) if trial.fit.ordinary(c)]
        exact_losses = [j for j,c in enumerate(r['children']) if c['labels']['256']['source']=='referee_one_ply_loss']
        labels = np.array([[c['labels'][b]['points'] for c in r['children']] for b in ('64','256')])
        pairs = []
        for a,b in combinations(valid,2):
            gaps = labels[:,a]-labels[:,b]
            if abs(gaps[0])>=.01 and gaps[1]!=0: pairs.append((a,b,gaps[1]))
        best = np.flatnonzero(labels[1]==labels[1].max())
        tags.update(r['children'][j].get('action','broad') for j in best)
        unique[r['children'][best[0]].get('action','broad') if len(best)==1 else 'tie'] += 1
        for model,name in enumerate(NAMES):
            for s,seed in enumerate(SEEDS):
                cp = values[f'{name}-{seed}'][i]
                a = by_fit[model,s]
                for j,k,gap in pairs:
                    a[0] += (1+np.sign((cp[j]-cp[k])*gap))/2
                    a[1] += 1
                pred = 1/(1+np.exp(-np.clip(cp[valid]/temperature[name],-60,60)))
                a[2:4] += [np.abs(pred-labels[1,valid]).sum(),len(valid)]
                # Credit predictions tied for first uniformly across the model's tied moves.
                top = np.flatnonzero(cp==cp.max())
                a[4:6] += [np.mean(labels[1,top]==labels[1].max()),1]
                if exact_losses and valid:
                    a[6:8] += [sum(j in exact_losses for j in top)/len(top),1]
    per_game = np.stack(list(groups.values()))
    overall = per_game.sum(axis=0)
    rng = np.random.default_rng(exp.BOOT)
    draws = rng.integers(len(groups),size=(10000,len(groups)))
    report = dict(roots=len(masks),games=len(groups),teacher_best_actions=dict(tags),teacher_unique_best=dict(unique))
    metrics = ['ordering','value_mae','best_of_three','chose_immediate_loss']
    for i,metric in enumerate(metrics):
        num,den = 2*i,2*i+1
        counts = overall[:,:,den]
        if np.any(counts!=counts[0,0]):
            raise ValueError('different scoring populations')
        item = dict(count=int(counts[0,0]), contributing_games=int((per_game[:,0,0,den]>0).sum()))
        report[metric]=item
        if not counts[0,0]: continue
        rates = overall[:,:,num]/counts
        item['rates'] = dict(zip(NAMES,rates.mean(axis=1).tolist()))
        if metric=='ordering':
            item['by_seed'] = dict(zip(NAMES,rates.tolist()))
        mean = per_game.mean(axis=2)
        sampled_den = mean[:,0,den][draws].sum(axis=1)
        keep = sampled_den>0
        effects = {}
        for a,b in CONTRASTS:
            ia,ib = NAMES.index(a),NAMES.index(b)
            diff = mean[:,ia,num]-mean[:,ib,num]
            boot = diff[draws].sum(axis=1)[keep]/sampled_den[keep]
            effects[a+'-'+b] = dict(difference=float((rates[ia]-rates[ib]).mean()),
                                    game_bootstrap95=np.quantile(boot,[.025,.975]).tolist())
        item['effects']=effects
    return report


def run():
    os.chdir(trial.ROOT)
    trial.build()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit_cfg = exp.pilot.load(trial.OUT/'config.json')
    prior = exp.pilot.load(trial.OUT/'summary.json')
    label_receipt = exp.pilot.load(exp.OUT/'label-summary.json')
    data = exp.OUT/'labels.json.gz'
    broad_archive = trial.task.OUT/'labels.json.gz'
    if (sha(data)!=label_receipt['labels'] or sha(broad_archive)!=fit_cfg['archive'] or
        sha(trial.task.pilot.NET)!=fit_cfg['prior'] or sha(trial.BUILD/'chushogi-ab')!=fit_cfg['binaries']['chushogi-ab']):
        raise ValueError('frozen source differs')
    rows = exp.task.read_archive(data)
    if len(rows)!=224 or len({r['seed'] for r in rows})!=224: raise ValueError('wrong targeted population')
    broad = exp.task.read_archive(broad_archive)
    old_train = [r for r in broad if r['split']=='train']
    old_eval = [r for r in broad if r['split']=='validation']
    train = old_train + [r for r in rows if r['split']=='train']
    held = [r for r in rows if r['split']=='test']
    assert (len(train),len(held),len(old_eval))==(1766,96,410)
    train_keys = {exp.task.input_key(c['sfen']) for r in train for c in [r,*r['children']]}
    if (train_keys & {exp.task.input_key(c['sfen']) for r in held+old_eval for c in [r,*r['children']]} or
        {r['seed'] for r in train} & {r['seed'] for r in held+old_eval}):
        raise ValueError('overlap between fitting and evaluation')
    path_map = {f'old_{arm}-{s}':trial.RUN/f'{arm}-full-{s}.nnue' for arm in ['control','distance'] for s in SEEDS}
    for name,p in path_map.items():
        if sha(p)!=prior['hashes'][p.stem]: raise ValueError('frozen fit changed')
    MODELS.mkdir(exist_ok=True)
    manifest(MODELS,dict(driver=sha(__file__),frozen_protocol=sha(exp.OUT/'config.json'),labels=sha(data),
             broad=sha(broad_archive),recipe=sha(trial.OUT/'config.json'),base_fit_source=sha(trial.__file__),
             prior_summary=sha(trial.OUT/'summary.json'),old_models={k:sha(p) for k,p in path_map.items()},
             seeds=SEEDS,epochs=trial.fit.EPOCHS,lr=trial.fit.LR,bootstrap=10000,bootstrap_seed=exp.BOOT,
             torch=str(torch.__version__),numpy=np.__version__,cpu=sorted(os.sched_getaffinity(0)),
             criterion='primary natural static ordering. Secondary two child plies, exact-loss choice and general validation'))
    original = trial.screen.base.read_net(trial.task.pilot.NET,16)
    all_eval = held+old_eval
    x,y,mask,_ = trial.prepare(train)
    valid_ids,_,_,_ = trial.prepare(all_eval)
    old_temp,new_temp = [trial.fit.calibrate(r) for r in [old_train,train]]
    temperature = {k:(old_temp if k.startswith('old') else new_temp) for k in NAMES}
    os.chdir(trial.BUILD)
    for arm in ['control','distance']:
        for seed in SEEDS:
            name = f'new_{arm}-{seed}'
            path = MODELS/(name+'.nnue')
            receipt = MODELS/(name+'.json')
            if not receipt.exists():
                start = time.monotonic()
                table,head = trial.train_model(path,(x[arm],y,mask),original,arm,seed,new_temp)
                elapsed = time.monotonic()-start
                checked = trial.screen.verify_and_score(path,all_eval,valid_ids[arm],table,head,new_temp)
                save(receipt,dict(model=sha(path),fit_seconds=elapsed,heldout_games=len(checked)))
            if sha(path)!=exp.pilot.load(receipt)['model']: raise ValueError('changed trained export')
            path_map[name]=path
    scores = {k:child_scores(trial.BUILD/'chushogi-ab',p,all_eval) for k,p in path_map.items()}
    deep = searched(path_map,held)
    subsets = {'broad':list(range(len(held),len(all_eval)))}
    for source in ('natural','guided'):
        subsets[source]=[i for i,r in enumerate(held) if r['source']==source]
        for role in ('attack','defense'):
            subsets[source+'_'+role]=[i for i in subsets[source] if held[i]['role']==role]
    report = dict(temperature=temperature,models={k:sha(v) for k,v in path_map.items()},
        fit_seconds=sum(exp.pilot.load(p)['fit_seconds'] for p in MODELS.glob('new_*.json')),
        correct_export_child_scores=len(all_eval)*3*6,static={},two_child_plies={},teacher_counts={})
    for name,indices in subsets.items():
        report['static'][name]=summarize(all_eval,scores,indices,temperature)
        if name!='broad':
            report['two_child_plies'][name]=summarize(held,deep,indices,temperature)
    for name,group in [('training',train[len(old_train):]),('heldout',held)]:
        report['teacher_counts'][name]=dict(Counter(c['labels']['256']['source'] for r in group for c in r['children']))
    raw = dict(seed=[r['seed'] for r in all_eval],sfen=[r['sfen'] for r in all_eval],
               static={k:a.tolist() for k,a in scores.items()},two_child_plies={k:a.tolist() for k,a in deep.items()})
    exp.pilot.archive(exp.OUT/'predictions.json.gz',raw)
    report['predictions']=sha(exp.OUT/'predictions.json.gz')
    save(exp.OUT/'results.json',report)
    print('Natural holdout',report['static']['natural']['ordering'],flush=True)


if __name__=='__main__':
    import fcntl
    with (exp.RUN/'fit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
