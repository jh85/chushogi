"""Fit the preregistered rollout student and run the independent equal-clock pilot."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import gzip
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
import disagreement_rollouts642 as exp
import lion_encounters_fit642 as prior
from common import manifest, save, sha
from move_ranking import ab_player, search, static

trial = prior.trial
OUT, RUN, SNAP = exp.OUT, exp.RUN, exp.SNAP
MODELS = OUT/'models'
CANDIDATE = MODELS/'challenger.nnue'
PRIOR = SNAP/'prior-signed.nnue'
MASKED = MODELS/'masked.nnue'


def read_archive(path):
    with gzip.open(path,'rt') as f:
        return json.load(f)


def bootstrap(values,seed,n=50000):
    a=np.asarray(values,dtype=float)
    if a.ndim!=1 or not len(a): raise ValueError('empty sample')
    means=np.random.default_rng(seed).choice(a,(n,len(a))).mean(axis=1)
    return np.quantile(means,[.025,.975]).tolist()


def adapt(rows):
    # The existing tensor builder names its two target columns after the historical
    # simulation budgets. The persisted rollout data has its own provenance.
    result=[]
    for r in rows:
        children=[]
        for c in r['children']:
            target=dict(points=c['train_target'],source='terminal_rollouts')
            children.append(dict(c,labels={'64':target,'256':target}))
        result.append(dict(r,children=[*children,children[1]]))
    return result


def verify_splits(cfg, original, extra):
    key=trial.task.input_key
    old={key(c['sfen']) for r in original for c in [r,*r['children']]}
    new={}
    openings={key(row['sfen']) for group in cfg['suites'].values() for row in group}
    if len(openings)!=60 or old & openings: raise ValueError('overlapping openings')
    parts={r['seed']:r['split'] for r in cfg['suites']['source']}
    for r in extra:
        if parts[r['seed']]!=r['split']: raise ValueError('source split changed')
        for c in [r,*r['children']]:
            k=key(c['sfen'])
            if k in old or k in openings or new.setdefault(k,r['seed'])!=r['seed']:
                raise ValueError('overlapping rollout feature vectors')
    return len(new)


def fit(cfg,rows):
    os.chdir(trial.BUILD)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    broad_path=trial.task.OUT/'labels.json.gz'
    earlier=prior.exp.OUT/'labels.json.gz'
    assert (sha(broad_path),sha(earlier))==(cfg['broad_labels'],cfg['earlier_labels'])
    original=read_archive(broad_path)+read_archive(earlier)
    train=[r for r in original if r['split']=='train']
    broad=[r for r in read_archive(broad_path) if r['split']=='validation']
    new=[r for r in rows if r['split']=='train']
    held=[r for r in rows if r['split']=='holdout']
    if len(train)!=1766 or len(broad)!=410 or not new or not held:
        raise ValueError('wrong training or holdout split')
    unique=verify_splits(cfg,original,rows)
    seed=cfg['fit_seed']
    old=exp.load(prior.exp.OUT/'results.json')
    assert old['models'][f'new_control-{seed}']==cfg['files']['prior-signed.nnue']==sha(PRIOR)
    temp=old['temperature']['new_control']
    initial=trial.screen.base.read_net(trial.task.pilot.NET,16)
    MODELS.mkdir(parents=True,exist_ok=True)
    manifest(MODELS,dict(protocol=sha(OUT/'config.json'),labels=sha(OUT/'labels.json.gz'),driver=sha(__file__),
             prior_model=sha(PRIOR),prior_weights=sha(trial.task.pilot.NET),temperature=temp,
             fit_seed=seed,epochs=trial.fit.EPOCHS,lr=trial.fit.LR,batch=trial.fit.BATCH,
             trainer=sha(trial.screen.__file__),cpu=exp.CORES[0],torch=str(torch.__version__),
             contingency='mask both rollout targets in shuffle control',unique_extra_inputs=unique))
    base_x,base_y,base_mask,_=trial.prepare(train)
    combined_x,targets,mask,_=trial.prepare(train+adapt(new))
    combined_x['control'][len(train):,2]=0
    targets[len(train):,2]=0
    # All new rows initially have source=terminal_rollouts and are inactive in
    # the ordinary-search mask. Enable their two real moves only for the candidate.
    assert not mask[len(train):].any()
    active=mask.clone()
    active[len(train):,:2]=True
    check=broad+adapt(held)
    ids=trial.prepare(check)[0]['control']
    arms=[('baseline',MODELS/'reproduced.nnue',(base_x['control'],base_y,base_mask)),
          ('masked',MASKED,(combined_x['control'],targets,mask)),
          ('challenger',CANDIDATE,(combined_x['control'],targets,active))]
    for name,path,data in arms:
        receipt=MODELS/(name+'.json')
        if not receipt.exists():
            start=time.monotonic()
            table,head=trial.train_model(path,data,initial,'control',seed,temp)
            elapsed=time.monotonic()-start
            trial.screen.verify_and_score(path,check,ids,table,head,temp)
            save(receipt,dict(model=sha(path),train_seconds=elapsed,parity_positions=len(check)*3))
        if sha(path)!=exp.load(receipt)['model']: raise ValueError('stored export changed')
    if sha(arms[0][1])!=sha(PRIOR): raise ValueError('could not reproduce playing incumbent')
    return held


def offline(rows,held,cfg):
    os.chdir(SNAP)
    paths={'incumbent':PRIOR,'masked':MASKED,'challenger':CANDIDATE}
    records=[]
    with ExitStack() as stack:
        engines={}
        for name,p in paths.items():
            en=ab_player(stack,str(p))
            for opt in cfg['options']:
                k,v=opt.split('=')
                en.send(f'setoption name {k} value {v}')
            en.ready()
            engines[name]=en
        for r in held:
            moves=r['moves']
            outcomes=np.array([np.mean(c['mover_points_by_ab_side']) for c in r['children']])
            stats={}
            for name,en in engines.items():
                candidates=[]
                for c in r['children']:
                    cp=-static(en,c['sfen'])
                    en.send('usinewgame')
                    en.send('position startpos moves '+' '.join([*moves,c['move']]))
                    val,_=search(en,2)
                    candidates.append((cp,-val))
                values=np.asarray(candidates)
                stats[name]={}
                for j,mode in enumerate(('static','two_plies')):
                    scores=values[:,j]
                    chosen=scores==scores.max()
                    stats[name][mode]=dict(cp=scores.tolist(),points=float(outcomes[chosen].mean()))
            records.append(dict(seed=r['seed'],window=r['window'],mover_points=outcomes.tolist(),scores=stats))
    save(OUT/'holdout-choices.json',records)
    rates={}
    effects={}
    for mode in ('static','two_plies'):
        grouped=defaultdict(list)
        for r in records:
            grouped[r['seed']].append([r['scores'][k][mode]['points'] for k in paths])
        points=np.array([np.mean(v,axis=0) for v in grouped.values()])
        rates[mode]=dict(zip(paths,points.mean(axis=0).tolist()))
        effects[mode]={}
        for i,control in enumerate(('incumbent','masked')):
            diff=points[:,2]-points[:,i]
            effects[mode][control]=dict(mean=float(diff.mean()),paired95=bootstrap(diff,exp.BOOT+1))
    stats={}
    for part in ('train','holdout'):
        selected=[r for r in rows if r['split']==part]
        # Rows follow the fixed [NNUE move, AlphaZero move] order. Outcomes are
        # from the original mover's perspective, including when that mover is gote.
        gaps=np.array([np.subtract(r['children'][1]['mover_points_by_ab_side'],
                                   r['children'][0]['mover_points_by_ab_side']) for r in selected])
        avg=gaps.mean(axis=1)
        stats[part]=dict(positions=len(selected),games=len({r['seed'] for r in selected}),
                az_better=int((avg>0).sum()),nnue_better=int((avg<0).sum()),equal=int((avg==0).sum()),
                both_assignments_favor_same=int((gaps[:,0]*gaps[:,1]>0).sum()),
                opposite_preferences=int((gaps[:,0]*gaps[:,1]<0).sum()),
                at_least_one_tie=int((gaps[:,0]*gaps[:,1]==0).sum()))
    save(OUT/'offline.json',dict(protocol=sha(OUT/'config.json'),labels=sha(OUT/'labels.json.gz'),
                choices=sha(OUT/'holdout-choices.json'),models={k:sha(p) for k,p in paths.items()},
                coverage=stats,rates=rates,effects=effects,bootstrap_unit='source game',resamples=50000))
    print('Holdout diagnostics',effects['two_plies'],flush=True)


def play_match(core):
    path=RUN/'match'/f'cpu{core:02d}'
    path.mkdir(parents=True,exist_ok=True)
    n=24//len(exp.CORES)
    cmd=[sys.executable,'research/match.py',path,'--a',CANDIDATE,'--b',PRIOR.name,
         '--cpu',core,'--pairs',n,'--seed',exp.MATCH_FIRST+exp.CORES.index(core)*n,
         '--all-openings','--opening',10,'--ms',250,'--grace',40,'--qdepth',2]
    for side in ('--opt-a','--opt-b'):
        for opt in exp.OPTIONS: cmd.extend([side,opt])
    with (path/'worker.log').open('a') as f:
        subprocess.run(list(map(str,cmd)),cwd=SNAP,stdout=f,stderr=subprocess.STDOUT,check=True)


def collect_match(cfg):
    games=[]
    blocks=[]
    n=24//len(exp.CORES)
    for i,core in enumerate(exp.CORES):
        path=RUN/'match'/f'cpu{core:02d}'
        block=exp.load(path/'config.json')
        expected=dict(a=str(CANDIDATE),b=PRIOR.name,ms=250,grace=40,qdepth=2,rules='lishogi',occurrences=4,
                      cap=1000,seed=exp.MATCH_FIRST+i*n,opening=10,all_openings=True,cpu=core,
                      pairs=n,opt_a=cfg['options'],opt_b=cfg['options'],threads=1,gpu='none')
        if any(block[k]!=v for k,v in expected.items()): raise ValueError('changed match settings')
        for k,h in block['files'].items():
            expected_hash=(sha(CANDIDATE) if k==str(CANDIDATE) else cfg['files'][str((SNAP/k).relative_to(SNAP))])
            if h!=expected_hash:
                raise ValueError('wrong match binary or export')
        blocks.append(block)
        for j in range(n):
            pair=i*n+j
            for side in (0,1):
                g=exp.load(path/f'game-{j:04d}-{side}.json')
                if (g['opening'],g['moves'][:10],g['pair'],g['side_a'])!=(10,cfg['suites']['match'][pair]['moves'],j,side):
                    raise ValueError('incorrect opening or colors')
                games.append(dict(g,pair=pair,cpu=core))
    scores=[g['score'] for g in games]
    ps=np.array(scores).reshape(-1,2).mean(axis=1)
    report=dict(games=len(games),pairs=len(ps),wins=scores.count(1),draws=scores.count(.5),losses=scores.count(0),
                score=statistics.mean(scores),paired95=bootstrap(ps,exp.BOOT),pair_scores=ps.tolist(),
                reasons=dict(Counter(g['reason'] for g in games)),challenger=sha(CANDIDATE),incumbent=sha(PRIOR))
    for side,name in [(True,'challenger_play'),(False,'incumbent_play')]:
        moves=[m for g in games for i,m in enumerate(g['trace'],g['opening']) if (i%2==g['side_a'])==side]
        assert sum(m['guardprobes'] for m in moves)>0
        report[name]=dict(median_depth=statistics.median(m['depth'] for m in moves),
                median_nodes=statistics.median(m['nodes'] for m in moves),decision_hours=sum(m['us'] for m in moves)/3.6e9,
                time_losses=sum(g['reason']=='time' and g['score']==int(not side) for g in games))
    dest=OUT/'match-games.json.gz'
    tmp=dest.with_name('pending-match.gz')
    prior.exp.pilot.archive(tmp,{'250':dict(config=dict(pairs=24,blocks=blocks),games=games,summary=report)})
    subprocess.run([sys.executable,'tests/ab_replay.py',tmp],cwd=SNAP,check=True)
    tmp.replace(dest)
    save(OUT/'match-summary.json',dict(report,archive=sha(dest),protocol=sha(OUT/'config.json')))
    print('Paired match',report['wins'],report['draws'],report['losses'],report['paired95'],flush=True)


def main():
    cfg=exp.load(OUT/'config.json')
    if cfg['design']!=sha(exp.DESIGN) or cfg['driver']!=sha(exp.__file__): raise ValueError('changed protocol')
    for k,h in cfg['files'].items():
        if sha(SNAP/k)!=h: raise ValueError('source snapshot changed')
    rows=read_archive(OUT/'labels.json.gz')
    cores=os.sched_getaffinity(0)
    if not set(exp.CORES)<=cores: raise ValueError('need fixed core allocation')
    os.sched_setaffinity(0,[exp.CORES[0]])
    try:
        held=fit(cfg,rows)
        offline(rows,held,cfg)
    finally:
        os.sched_setaffinity(0,cores)
    manifest(OUT/'match',dict(protocol=sha(OUT/'config.json'),driver=sha(__file__),challenger=sha(CANDIDATE),
                incumbent=sha(PRIOR),fit=sha(MODELS/'config.json'),paired_openings=24,ms=250,early_stop=False))
    with ThreadPoolExecutor(len(exp.CORES)) as pool:
        list(pool.map(play_match,exp.CORES))
    collect_match(cfg)


if __name__=='__main__':
    (OUT/'match').mkdir(exist_ok=True,parents=True)
    with (RUN/'fit-match.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
