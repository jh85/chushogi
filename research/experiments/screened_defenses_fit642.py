"""Fit paired signed-16 students and compare their two-ply choices on all reserved pairs."""
import fcntl
from itertools import combinations
import os
import time

import numpy as np
import torch

import screened_defenses642 as exp
import surviving_defenses_fit642 as fit
from common import manifest, save, sha

trial=fit.trial
MODELS=exp.OUT/'models'
SEEDS=fit.SEEDS
NAMES=('prior','shallow','deep')


def parity_rows(held):
    # Older three-slot parity and feature utilities expect the two labels to be called 64 and 256.
    return fit.padded([dict(r,children=[dict(c,labels={'64':c['labels']['256'],'256':c['labels']['1024']})
                       for c in r['children']]) for r in held])


def train(training,extra,held,broad,previous):
    original=trial.screen.base.read_net(exp.pilot.NET,16)
    temp=previous['temperature']['new_control']
    ids,y,mask,_=trial.prepare(training+fit.padded(extra))
    inputs=ids['control']
    n=len(training)
    # Every screened pair enters both arms, even if another search budget finds a proof.
    mask[n:,:2]=True
    inputs[n:,2]=0
    y[n:,2]=0
    mask[n:,2]=False
    deep_y=y.clone()
    deep_y[n:,:2,1]=torch.tensor([[c['labels']['1024']['points'] for c in r['children']] for r in extra])
    check=parity_rows(held)+broad
    v,_,_,_=trial.prepare(check)
    paths={}
    for seed in SEEDS:
        prior=exp.prev.OUT/'models'/f'new_control-{seed}.nnue'
        if sha(prior)!=previous['models'][f'new_control-{seed}']: raise ValueError('changed prior export')
        paths[f'prior-{seed}']=prior
        for arm,target in [('shallow',y),('deep',deep_y)]:
            name=f'{arm}-{seed}'
            path,receipt=MODELS/(name+'.nnue'),MODELS/(name+'.json')
            if not receipt.exists():
                start=time.monotonic()
                table,head=trial.train_model(path,(inputs,target,mask),original,'control',seed,temp)
                elapsed=time.monotonic()-start
                trial.screen.verify_and_score(path,check,v['control'],table,head,temp)
                save(receipt,dict(model=sha(path),fit_seconds=elapsed,unique_parity_checks=len(held)*2+len(broad)*3))
            if sha(path)!=exp.pilot.load(receipt)['model']: raise ValueError('changed fitted model')
            paths[name]=path
    return paths


def direction(pred):
    return np.sign(pred[...,0]-pred[...,1])


def summarize(rows,pred):
    a,b=np.array([[c['labels']['1024']['points'] for c in r['children']] for r in rows]).T
    higher=np.array([exp.passed(r,1024) for r in rows])
    choices={name:np.array([direction(pred[f'{name}-{s}']) for s in SEEDS]) for name in NAMES}
    values={k:(a+b)/2+sign*(a-b)/2 for k,sign in choices.items()}
    credits={k:(1+sign[:,higher]*np.sign((a-b)[higher]))/2 for k,sign in choices.items()}
    rng=np.random.default_rng(exp.design.BOOT)
    draws=rng.integers(len(rows),size=(10000,len(rows)))
    sep=int(higher.sum())
    secondary_draws=rng.integers(sep,size=(10000,sep)) if sep else None
    def effect(d,resamples):
        game=d.mean(axis=0)
        return dict(mean=float(game.mean()),paired95=fit.interval(game,resamples),
                    by_seed=d.mean(axis=1).tolist(),games=len(game))
    reports={}
    for k in NAMES:
        reports[k]=dict(defender_points=float(values[k].mean()),oracle_shortfall=float(
            (np.maximum(a,b)-values[k]).mean()),agreement=float(credits[k].mean()) if sep else None,
            tied_choices=int((choices[k]==0).sum()))
    effects={}
    for left,right in [('deep','shallow'),('deep','prior'),('shallow','prior')]:
        key=left+'-'+right
        delta=choices[left]!=choices[right]
        effects[key]=dict(points=effect(values[left]-values[right],draws),
            agreement=effect(credits[left]-credits[right],secondary_draws) if sep else None,
            games_with_a_different_choice=int(delta.any(axis=0).sum()),
            different_choices_by_seed=delta.sum(axis=1).tolist())
    return dict(games=len(rows),separated_ordinary_at_1024=sep,arms=reports,effects=effects)


def screen_summary(rows):
    cells=np.zeros((2,2),dtype=int)
    same=reverse=0
    for r in rows:
        lo,hi=exp.passed(r,256),exp.passed(r,1024)
        cells[int(lo),int(hi)]+=1
        if lo and hi:
            if fit.gap(r,256)*fit.gap(r,1024)>0: same+=1
            else: reverse+=1
    return dict(neither=int(cells[0,0]),deep_only=int(cells[0,1]),shallow_only=int(cells[1,0]),
                both=int(cells[1,1]),same_on_both=same,reversed_on_both=reverse)


def broad_check(rows,pred):
    rates={}
    for name in NAMES:
        scores=[]
        for s in SEEDS:
            credits=[]
            for r,cp in zip(rows,pred[f'{name}-{s}'],strict=True):
                for a,b in combinations(range(3),2):
                    ca,cb=r['children'][a],r['children'][b]
                    if not (trial.fit.ordinary(ca) and trial.fit.ordinary(cb)): continue
                    low,hi=(ca['labels'][k]['points']-cb['labels'][k]['points'] for k in ('64','256'))
                    if abs(low)>=.01 and hi!=0: credits.append((1+np.sign((cp[a]-cp[b])*hi))/2)
            if len(credits)!=463: raise ValueError('broad validation denominator changed')
            scores.append(np.mean(credits))
        rates[name]=dict(agreement=np.mean(scores),by_seed=scores)
    return rates


def run():
    os.chdir(exp.ROOT)
    trial.build()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    protocol=exp.pilot.load(exp.OUT/'config.json')
    if SEEDS!=protocol['training_seeds']: raise ValueError('training seeds changed')
    prev=exp.pilot.load(exp.prev.OUT/'results.json')
    base=exp.pilot.load(trial.OUT/'config.json')
    archive=exp.OUT/'labels.json.gz'
    earlier=exp.prev.OUT/'labels.json.gz'
    broad_archive=exp.task.OUT/'labels.json.gz'
    for p,h in [(archive,exp.pilot.load(exp.OUT/'label-summary.json')['labels']),
                (earlier,exp.pilot.load(exp.prev.OUT/'label-summary.json')['labels']),
                (broad_archive,base['archive']),(exp.pilot.NET,base['prior']),
                *((trial.BUILD/k,v) for k,v in base['binaries'].items()),
                *((exp.ROOT/k,v) for k,v in base['files'].items())]:
        if sha(p)!=h: raise ValueError(f'changed frozen input {p}')
    rows=exp.task.read_archive(archive)
    broad=exp.task.read_archive(broad_archive)
    training=[r for r in broad+exp.task.read_archive(earlier) if r['split']=='train']
    broad_eval=[r for r in broad if r['split']=='validation']
    extra=[r for r in rows if r['split']=='train']
    held=[r for r in rows if r['split']=='test']
    if (len(training),len(extra),len(broad_eval))!=(1766,exp.design.TARGET,410) or not held:
        raise ValueError('wrong splits')
    if len({r['seed'] for r in rows})!=len(rows) or not all(exp.passed(r,256) for r in extra):
        raise ValueError('wrong training selection')
    if {r['seed'] for r in held}!=set(protocol['holdout_game_seeds']) & {r['seed'] for r in rows}:
        raise ValueError('wrong holdout assignment')
    def keys(group):
        return {exp.task.input_key(c['sfen']) for r in group for c in [r,*r['children']]}
    if keys(training+extra) & keys(held+broad_eval) or {r['seed'] for r in training+extra} & {
            r['seed'] for r in held+broad_eval}: raise ValueError('training/holdout overlap')
    manifest(MODELS,dict(driver=sha(__file__),protocol=sha(exp.OUT/'config.json'),seeds=SEEDS,labels=sha(archive),
        earlier=sha(earlier),broad=sha(broad_archive),recipe=sha(trial.OUT/'config.json'),
        previous=sha(exp.prev.OUT/'results.json'),temperature=prev['temperature']['new_control'],
        epochs=trial.fit.EPOCHS,batch=trial.fit.BATCH,lr=trial.fit.LR,ranking_weight=trial.fit.PAIR_WEIGHT,
        all_selected_children_active=True,shared_margin_budget=64,high_budgets=[256,1024],
        frozen_core=0,cap_cp=base['cap_cp'],cpu=sorted(os.sched_getaffinity(0)),gpu='none',
        torch=str(torch.__version__),numpy=np.__version__))
    os.chdir(trial.BUILD)
    paths=train(training,extra,held,broad_eval,prev)
    start=time.monotonic()
    engine=trial.BUILD/'chushogi-ab'
    static={k:fit.child_scores(engine,p,fit.padded(held))[:,:2] for k,p in paths.items()}
    broad_cp={k:fit.child_scores(engine,p,broad_eval) for k,p in paths.items()}
    depth2=fit.searched(paths,held,2)
    elapsed=time.monotonic()-start
    raw=dict(game_ids=[r['seed'] for r in held],broad_game_ids=[r['seed'] for r in broad_eval])
    for k,values in [('static',static),('depth2',depth2),('broad_cp',broad_cp)]:
        raw[k]={name:v.tolist() for name,v in values.items()}
    exp.pilot.archive(exp.OUT/'predictions.json.gz',raw)
    report=dict(static=summarize(held,static),depth2=summarize(held,depth2),broad=broad_check(broad_eval,broad_cp),
        training_screen=screen_summary(extra),reserved_screen=screen_summary(held),
        predictions_sha256=sha(exp.OUT/'predictions.json.gz'),models={k:sha(p) for k,p in paths.items()},
        fit_seconds=sum(exp.pilot.load(p)['fit_seconds'] for p in MODELS.glob('*-*.json')),
        evaluation_seconds=elapsed,unique_parity_checks=6*(len(held)*2+len(broad_eval)*3))
    save(exp.OUT/'results.json',report)
    print(report['depth2']['effects']['deep-shallow'],flush=True)


if __name__=='__main__':
    with (exp.RUN/'fit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
