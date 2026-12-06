"""Recalculate the screen, archive provenance and paired primary estimate independently."""
from collections import Counter
from contextlib import ExitStack, closing
from pathlib import Path
import random
import sys
import tempfile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
import screened_defenses642 as exp
from common import save, sha


def qualifies(row,budget):
    labels=[c['labels'][str(budget)] for c in row['children']]
    ordinary=all(not l['search']['proven_mate'] and not l['search']['all_root_moves_lost'] for l in labels)
    a,b=[1.-l['search']['root_score'] for l in labels]
    return ordinary and abs(a-b)>=.01


def run():
    out=exp.OUT
    load=exp.pilot.load
    archive=lambda k: exp.task.read_archive(out/(k+'.json.gz'))
    cfg=load(out/'config.json')
    sel=load(out/'selection.json')
    receipt=load(out/'label-summary.json')
    result=load(out/'results.json')
    for name,expected in [('plan',sel['plan']),('screen',receipt['screen']),('labels',receipt['labels']),
                          ('predictions',result['predictions_sha256'])]:
        assert sha(out/(name+'.json.gz'))==expected
    plan,screen,labels,raw=map(archive,['plan','screen','labels','predictions'])
    reserved=cfg['holdout_game_seeds']
    train_order=cfg['training_game_order']
    shuffle=list(range(cfg['first_seed'],cfg['first_seed']+cfg['game_count']))
    random.Random(cfg['split_seed']).shuffle(shuffle)
    assert shuffle==reserved+train_order and len(reserved)==512
    pids=[r['seed'] for r in plan]
    assert len(pids)==len(set(pids))
    planned=set(pids)
    assert pids==[s for s in shuffle if s in planned]
    seen_positions=set()
    for row in plan:
        keys={exp.task.input_key(pos) for pos in [row['before'],row['sfen'],*(c['sfen'] for c in row['children'])]}
        assert not seen_positions.intersection(keys)
        seen_positions.update(keys)
    tr=[s for s in train_order if s in planned]
    def ids(rows): return [r['seed'] for r in rows]
    assert ids(screen)==tr[:receipt['screened']]
    accept=[r for r in screen if qualifies(r,256)]
    assert len(accept)==cfg['stop_after_training_passes'] and accept[-1]['seed']==screen[-1]['seed']
    held=[r for r in labels if r['split']=='test']
    added=[r for r in labels if r['split']=='train']
    assert ids(held)==[s for s in reserved if s in planned]==raw['game_ids']
    assert ids(accept)==ids(added)
    for screened,deep in zip(accept,added,strict=True):
        assert [c['labels']['256'] for c in screened['children']]==[c['labels']['256'] for c in deep['children']]
    all_unique={r['seed']:r for r in screen+labels}
    by_seed={r['seed']:r for r in plan}
    calls=Counter()
    proofs=Counter()
    total_seconds=Counter()
    checked=0
    overrides=0
    for seed,r in all_unique.items():
        p=by_seed[seed]
        assert all(v==r[k] for k,v in p.items() if k!='children')
        assert len({exp.pilot.board_key(c['sfen']) for c in r['children']})==2
        for planned_c,c in zip(p['children'],r['children'],strict=True):
            assert all(c[k]==v for k,v in planned_c.items())
            checked+=c['verified_countermoves']
            assert c['verified_countermoves']>0
            for budget,l in c['labels'].items():
                a=l['search']
                v=0. if a['proven_mate'] else 1. if a['all_root_moves_lost'] else 1.-a['root_score']
                flags=a['proven_mate'] or a['all_root_moves_lost']
                assert abs(l['points']-v)<1e-12 and abs(l['raw_points']-(1-a['root_score']))<1e-12
                assert flags or a['visits']==int(budget)
                assert (l['source']=='search')== (not flags)
                overrides+=int(abs(l['points']-l['raw_points'])>1e-12)
                calls[budget]+=1
                proofs[budget]+=int(flags)
                total_seconds[budget]+=a['search_wall_seconds']
    assert calls=={'64':len(added)*2,'256':(len(screen)+len(held))*2,'1024':len(labels)*2}
    cells=Counter((qualifies(r,256),qualifies(r,1024)) for r in held)
    s=result['reserved_screen']
    assert [cells[i] for i in [(False,False),(True,False),(False,True),(True,True)]]==[
           s['neither'],s['shallow_only'],s['deep_only'],s['both']]
    for name,digest in result['models'].items():
        if name.startswith('prior-'):
            file=exp.prev.OUT/'models'/('new_control-'+name.split('-')[1]+'.nnue')
        else: file=out/'models'/(name+'.nnue')
        assert sha(file)==digest
    deltas=[]
    for i,row in enumerate(held):
        values=[c['labels']['1024']['points'] for c in row['children']]
        pair=[]
        for seed in cfg['training_seeds']:
            points=[]
            for arm in ('deep','shallow'):
                cp=raw['depth2'][f'{arm}-{seed}'][i]
                points.append(sum(values)/2 if cp[0]==cp[1] else values[int(cp[1]>cp[0])])
            pair.append(points[0]-points[1])
        deltas.append(np.mean(pair))
    rng=np.random.default_rng(cfg['bootstrap_seed'])
    estimates=[]
    for _ in range(cfg['bootstrap_samples']//100):
        estimates.extend(np.asarray(deltas)[rng.integers(len(held),size=(100,len(held)))].mean(axis=1))
    primary=result['depth2']['effects']['deep-shallow']['points']
    np.testing.assert_allclose(primary['mean'],np.mean(deltas),atol=1e-14)
    np.testing.assert_allclose(primary['paired95'],np.quantile(estimates,[.025,.975]),atol=1e-14)
    # Independently restart the teacher on the first passing training pair, on the audit core.
    sample=accept[0]
    with tempfile.TemporaryDirectory(dir=exp.RUN) as tmp, ExitStack() as stack:
        port=stack.enter_context(exp.pilot.eval_server(str(exp.prev.CHECKPOINT),Path(tmp)))
        az=stack.enter_context(closing(exp.pilot.Player('./chushogi-az','',port=port)))
        for c in sample['children']:
            a=exp.pilot.analysis(az,[*sample['moves'],c['move']],256)
            stored=c['labels']['256']['search']
            assert all(a[k]==v for k,v in stored.items() if k!='search_wall_seconds')
    save(out/'verification.json',dict(driver=sha(__file__),results=sha(out/'results.json'),
        screened=len(screen),training=len(added),holdout=len(held),unique_teacher_searches=dict(calls),
        proof_flags=dict(proofs),proof_score_overrides=overrides,teacher_search_seconds=dict(total_seconds),
        counter_replies_in_distinct_children=checked,replayed_256_children=2,replay_seed=sample['seed'],primary=primary['mean'],paired95=primary['paired95']))
    print('Reproduced screen membership, all teacher budgets and perspectives, nine export hashes and paired estimate.')


if __name__=='__main__':
    run()
