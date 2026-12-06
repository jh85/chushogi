"""Controlled 256- versus 1024-label NNUE training and surviving-defense evaluation."""
from collections import Counter
from contextlib import ExitStack
import fcntl
from itertools import combinations
import os
import time
import numpy as np
import torch

import lion_royal642 as trial
import surviving_defenses642 as exp
from lion_royal_ablation642 import child_scores
from common import manifest, save, sha

SEEDS = list(trial.screen.SEEDS)
MODELS = exp.OUT/'models'
ARMS = ['control','distance']
NAMES = [f'{recipe}_{arm}' for recipe in ('previous','shallow','deep') for arm in ARMS]
CONTRASTS = [('deep_control','previous_control'),('deep_control','shallow_control'),
             ('deep_distance','previous_distance'),('deep_distance','shallow_distance'),
             ('deep_distance','deep_control'),('previous_distance','previous_control')]


def padded(rows):
    # The established mixed-corpus trainer accepts three slots. Pad only the in-memory tensor input.
    return [dict(r,children=[*r['children'],r['children'][1]]) for r in rows]


def ordinary(child,budgets):
    labels = [child['labels'][str(b)] for b in budgets]
    return all(l['source']=='search' and not l['search']['all_root_moves_lost']
               and not l['search']['proven_mate'] for l in labels)


def gap(row,budget):
    a,b = [c['labels'][str(budget)]['points'] for c in row['children']]
    return a-b


def eligible(row,low=256,high=1024):
    return (all(ordinary(c,(low,high)) for c in row['children']) and
            abs(gap(row,low))>=.01 and gap(row,high)!=0)


def train(training,extra,held,broad_eval,previous):
    original = trial.screen.base.read_net(trial.task.pilot.NET,16)
    temp = previous['temperature']['new_control']
    ids,targets,mask,_ = trial.prepare(training+padded(extra))
    n = len(training)
    mask[n:,2]=False
    targets[n:,2]=0
    for x in ids.values(): x[n:,2]=0
    for i,r in enumerate(extra,n):
        for j,c in enumerate(r['children']):
            if bool(mask[i,j])!=ordinary(c,exp.BUDGETS): raise ValueError('label eligibility mismatch')
    deep_targets = targets.clone()
    deep_targets[n:,:2,1] = torch.tensor([[c['labels']['1024']['points'] for c in r['children']] for r in extra])
    verification = padded(held)+broad_eval
    test_ids,_,_,_ = trial.prepare(verification)
    paths = {}
    for arm in ARMS:
        for s in SEEDS:
            old = exp.prev.OUT/'models'/f'new_{arm}-{s}.nnue'
            if sha(old)!=previous['models'][f'new_{arm}-{s}']: raise ValueError('previous model changed')
            paths[f'previous_{arm}-{s}']=old
            for recipe,y in [('shallow',targets),('deep',deep_targets)]:
                name=f'{recipe}_{arm}-{s}'
                path,receipt = MODELS/(name+'.nnue'), MODELS/(name+'.json')
                if not receipt.exists():
                    start=time.monotonic()
                    table,head=trial.train_model(path,(ids[arm],y,mask),original,arm,s,temp)
                    elapsed=time.monotonic()-start
                    trial.screen.verify_and_score(path,verification,test_ids[arm],table,head,temp)
                    save(receipt,dict(model=sha(path),fit_seconds=elapsed))
                if sha(path)!=exp.pilot.load(receipt)['model']: raise ValueError('changed fitted export')
                paths[name]=path
    return paths


def searched(paths,rows,depth):
    values = {name:[] for name in paths}
    with ExitStack() as stack:
        for name,path in paths.items():
            engine = trial.task.pilot.ab_player(stack,str(path))
            for r in rows:
                child_cp = []
                for c in r['children']:
                    engine.send('position startpos moves '+' '.join([*r['moves'],c['move']]))
                    score,_ = trial.task.pilot.search(engine,depth)
                    child_cp.append(-score)
                values[name].append(child_cp)
    return {k:np.asarray(v) for k,v in values.items()}


def interval(values,draws):
    return np.quantile(values[draws].mean(axis=1),[.025,.975]).tolist()


def summarize(rows,pred,names,seeds):
    # One pair per source game. A tied student gets half credit. Retain the teacher's reversals.
    results = {}
    for source in ('natural','guided'):
        group = [i for i,r in enumerate(rows) if r['source']==source]
        keep = np.array([i for i in group if eligible(rows[i])],dtype=int)
        if not len(keep): raise ValueError('empty primary population')
        diffs = np.array([gap(rows[i],1024) for i in group])
        gains,regrets,rates = {},{},{}
        case_gaps = np.array([gap(rows[i],1024) for i in keep])
        for name in names:
            by_seed,regret = [],[]
            for seed in seeds:
                cp=pred[f'{name}-{seed}']
                sign=np.sign(cp[:,0]-cp[:,1])
                by_seed.append((1+sign[keep]*np.sign(case_gaps))/2)
                regret.append((abs(diffs)-sign[group]*diffs)/2)
            gains[name]=np.mean(by_seed,axis=0)
            regrets[name]=np.mean(regret,axis=0)
            rates[name]=dict(agreement=gains[name].mean(),agreement_by_seed=np.mean(by_seed,axis=1).tolist(),
                             all_pair_regret=regrets[name].mean())
        rng=np.random.default_rng(exp.BOOT)
        draws=rng.integers(len(keep),size=(10000,len(keep)))
        all_draws=rng.integers(len(group),size=(10000,len(group)))
        effects={}
        for a,b in CONTRASTS:
            if a in names and b in names:
                d=gains[a]-gains[b]
                dr=regrets[a]-regrets[b]
                effects[a+'-'+b]=dict(agreement=d.mean(),paired95=interval(d,draws),
                    regret=dr.mean(),regret_paired95=interval(dr,all_draws))
        results[source]=dict(total=len(group),eligible=len(keep),rates=rates,effects=effects)
    return results


def teacher_summary(rows):
    out={}
    for source in ('natural','guided'):
        group=[r for r in rows if r['source']==source]
        stats={}
        for low,high in [(64,256),(256,1024),(1024,4096)]:
            subset=[r for r in group if str(high) in r['children'][0]['labels']]
            if not subset: continue
            ordinary_rows=[r for r in subset if all(ordinary(c,(low,high)) for c in r['children'])]
            scored=[r for r in ordinary_rows if eligible(r,low,high)]
            agreement=sum(gap(r,low)*gap(r,high)>0 for r in scored)
            stats[f'{low}-{high}']=dict(available=len(subset),both_ordinary=len(ordinary_rows),
                eligible=len(scored),same=agreement,reversed=len(scored)-agreement,
                median_deeper_gap=float(np.median([abs(gap(r,high)) for r in subset])))
        losses = [sum(c['labels']['1024']['search']['proven_mate'] for c in r['children']) for r in group]
        out[source]=dict(games=len(group),budgets=stats,one_defense_allows_proven_mate=losses.count(1),
                         both_defenses_allow_proven_mate=losses.count(2),action_pairs=dict(Counter(
            '-'.join(sorted(c['action'] for c in r['children'])) for r in group)))
    return out


def distance_input(child):
    ds = trial.distances(child['sfen'])
    return tuple(ds.count(d)-ds.count(-d) for d in range(1,12))


def inspect_pairs(held):
    coverage={}
    for source in ('natural','guided'):
        rows=[r for r in held if r['source']==source]
        groups={'all':rows,'eligible':[r for r in rows if eligible(r)]}
        coverage[source]={k:dict(pairs=len(rs),different=sum(
            distance_input(r['children'][0])!=distance_input(r['children'][1]) for r in rs))
            for k,rs in groups.items()}
    spot=[r for r in held if r['spot_check'] and eligible(r,1024,4096) and gap(r,1024)*gap(r,4096)>0]
    flips=[r for r in spot if eligible(r) and gap(r,256)*gap(r,1024)<0]
    example=None
    if spot:
        r=max(flips or spot,key=lambda r: abs(gap(r,4096)))
        example=dict(rule='largest 4096 gap among confirmed spot-check reversals, else largest confirmed gap',
            game=r['seed'],ply=r['ply'],sfen=r['sfen'],approach=r['approach'],
            defenses=[dict(move=c['move'],action=c['action'],
                      defending_points={b:l['points'] for b,l in c['labels'].items()}) for c in r['children']])
    return dict(distance_features=coverage,example=example)


def broad_check(rows,pred):
    result={}
    for name in NAMES:
        credit=0
        n=0
        for s in SEEDS:
            for r,values in zip(rows,pred[f'{name}-{s}'],strict=True):
                for a,b in combinations(range(3),2):
                    ca,cb=r['children'][a],r['children'][b]
                    if not trial.fit.ordinary(ca) or not trial.fit.ordinary(cb): continue
                    low,high=(ca['labels'][k]['points']-cb['labels'][k]['points'] for k in ('64','256'))
                    if abs(low)>=.01 and high!=0:
                        credit+=(1+np.sign((values[a]-values[b])*high))/2
                        n+=1
        if n!=463*len(SEEDS): raise ValueError('broad validation population changed')
        result[name]=credit/n
    return result


def run():
    os.chdir(exp.ROOT)
    trial.build()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    previous=exp.pilot.load(exp.prev.OUT/'results.json')
    base_cfg=exp.pilot.load(trial.OUT/'config.json')
    archive=exp.OUT/'labels.json.gz'
    previous_labels=exp.prev.OUT/'labels.json.gz'
    broad_labels=exp.task.OUT/'labels.json.gz'
    for p,d in [(archive,exp.pilot.load(exp.OUT/'label-summary.json')['labels']),
                (previous_labels,exp.pilot.load(exp.prev.OUT/'label-summary.json')['labels']),
                (broad_labels,base_cfg['archive']),(trial.task.pilot.NET,base_cfg['prior']),
                (trial.BUILD/'chushogi-ab',base_cfg['binaries']['chushogi-ab'])]:
        if sha(p)!=d: raise ValueError(f'changed frozen input {p}')
    rows=exp.task.read_archive(archive)
    broad=exp.task.read_archive(broad_labels)
    previous_rows=exp.task.read_archive(previous_labels)
    training=[r for r in broad+previous_rows if r['split']=='train']
    broad_eval=[r for r in broad if r['split']=='validation']
    extra=[r for r in rows if r['split']=='train']
    held=[r for r in rows if r['split']=='test']
    if (len(training),len(extra),len(held),len(broad_eval))!=(1766,128,128,410):
        raise ValueError('unexpected splits')
    if len({r['seed'] for r in rows})!=len(rows): raise ValueError('reused game')
    histories={r['seed'] for r in training+extra}
    keys={exp.task.input_key(c['sfen']) for r in training+extra for c in [r,*r['children']]}
    if histories & {r['seed'] for r in held+broad_eval} or keys & {
            exp.task.input_key(c['sfen']) for r in held+broad_eval for c in [r,*r['children']]}:
        raise ValueError('fitting and evaluation overlap')
    MODELS.mkdir(exist_ok=True)
    manifest(MODELS,dict(driver=sha(__file__),protocol=sha(exp.OUT/'config.json'),previous=sha(exp.prev.OUT/'results.json'),
         labels=sha(archive),prior_labels=sha(previous_labels),broad=sha(broad_labels),recipe=sha(trial.OUT/'config.json'),
         seeds=SEEDS,temperature=previous['temperature']['new_control'],epochs=trial.fit.EPOCHS,
         training='1766 previous roots plus 128 defense pairs once; padded slot masked in both losses',
         budgets='64 for margin weights, 256 or 1024 as target, ordinary masks shared across arms',
         cpu=sorted(os.sched_getaffinity(0)),torch=str(torch.__version__),numpy=np.__version__,gpu='none'))
    os.chdir(trial.BUILD)
    paths=train(training,extra,held,broad_eval,previous)
    static={k:child_scores(trial.BUILD/'chushogi-ab',p,padded(held))[:,:2] for k,p in paths.items()}
    broad_cp={k:child_scores(trial.BUILD/'chushogi-ab',p,broad_eval) for k,p in paths.items()}
    depth2=searched(paths,held,2)
    diagnostic=['previous_control','deep_control']
    depth3=searched({f'{k}-{SEEDS[0]}':paths[f'{k}-{SEEDS[0]}'] for k in diagnostic},held,3)
    raw=dict(game_ids=[r['seed'] for r in held],broad_game_ids=[r['seed'] for r in broad_eval],
             broad_cp=broad_cp,static=static,depth2=depth2,depth3=depth3)
    for key in ['static','depth2','depth3','broad_cp']: raw[key]={k:v.tolist() for k,v in raw[key].items()}
    exp.pilot.archive(exp.OUT/'predictions.json.gz',raw)
    report=dict(teacher_train=teacher_summary(extra),teacher_test=teacher_summary(held),pair_diagnostics=inspect_pairs(held),
        static=summarize(held,static,NAMES,SEEDS),depth2=summarize(held,depth2,NAMES,SEEDS),
        depth3=summarize(held,depth3,diagnostic,[SEEDS[0]]),broad_ordering=broad_check(broad_eval,broad_cp),
        model_sha256={k:sha(p) for k,p in paths.items()},predictions_sha256=sha(exp.OUT/'predictions.json.gz'),
        fit_seconds=sum(exp.pilot.load(MODELS/(name+'.json'))['fit_seconds'] for name in paths if not name.startswith('previous_')),
        unique_parity_checks=(len(broad_eval)*3+len(held)*2)*12)
    save(exp.OUT/'results.json',report)
    print('Natural primary result',report['depth2']['natural']['effects']['deep_control-previous_control'],flush=True)


if __name__=='__main__':
    with (exp.RUN/'fit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
