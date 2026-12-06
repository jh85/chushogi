"""Verify the defense-pair plan and independently tally the primary experiment from its archives."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
import surviving_defenses642 as exp
from common import sha


def read(path):
    with gzip.open(path,'rt') as f:
        return json.load(f)


def audit_plan(plan):
    cohorts=Counter((r['source'],r['split']) for r in plan)
    assert cohorts=={('natural','train'):128,('natural','test'):96,('guided','test'):32}
    assert len({r['seed'] for r in plan})==256
    assert len({tuple(r['moves'][:10]) for r in plan})==256
    protected={}
    for r in plan:
        a,b=r['children']
        assert r['moves'][-1]==r['approach'] and r['ply']==len(r['moves'])
        assert exp.pilot.board_key(a['sfen'])!=exp.pilot.board_key(b['sfen'])
        for c in [r,a,b]:
            k=exp.task.input_key(c['sfen'])
            assert protected.setdefault(k,r['seed'])==r['seed']
    assert sum(r['spot_check'] for r in plan)==16
    assert all((r['source'],r['split'])==('natural','test') for r in plan if r['spot_check'])
    print('Unique source games, opening histories, cross-game model inputs and sampled continuations verified.')


def audit_labels(plan,rows):
    elapsed=0
    checks=0
    count=Counter()
    for r,p in zip(rows,plan,strict=True):
        assert r['seed']==p['seed'] and r['moves']==p['moves'] and r['sfen']==p['sfen']
        for c,pc in zip(r['children'],p['children'],strict=True):
            assert c['sfen']==pc['sfen'] and c['move']==pc['move']
            assert c['verified_countermoves']>0
            checks+=c['verified_countermoves']
            for budget,lab in c['labels'].items():
                search=lab['search']
                assert np.isclose(1-search['root_score'],lab['points'],rtol=0,atol=1e-8)
                if not search['proven_mate'] and not search['all_root_moves_lost']:
                    assert search['visits']==int(budget)
                count[budget]+=1
                elapsed+=search['search_wall_seconds']
    assert count=={'64':512,'256':512,'1024':512,'4096':32}
    assert checks==exp.pilot.load(exp.OUT/'label-summary.json')['countermoves_checked']
    print('Verified teacher perspective, search counts, provenance and',checks,'legal countermoves.')
    return elapsed


def audit_results(rows):
    raw=read(exp.OUT/'predictions.json.gz')
    result=exp.pilot.load(exp.OUT/'results.json')
    assert result['predictions_sha256']==sha(exp.OUT/'predictions.json.gz')
    held=[r for r in rows if r['split']=='test']
    assert raw['game_ids']==[r['seed'] for r in held]
    for arm,h in result['model_sha256'].items():
        if arm.startswith('previous_'):
            path=exp.prev.OUT/'models'/(arm.replace('previous_','new_')+'.nnue')
        else:
            path=exp.OUT/'models'/(arm+'.nnue')
        assert h==sha(path)
    natural=[i for i,r in enumerate(held) if r['source']=='natural']
    keep=[]
    for i in natural:
        a,b=held[i]['children']
        if any(c['labels'][k]['source']!='search' or c['labels'][k]['search']['all_root_moves_lost']
               or c['labels'][k]['search']['proven_mate'] for c in (a,b) for k in ('256','1024')): continue
        low,high=[a['labels'][k]['points']-b['labels'][k]['points'] for k in ('256','1024')]
        if abs(low)>=.01 and high: keep.append((i,high))
    diff=np.zeros(len(keep))
    for name,weight in [('previous_control',-1),('deep_control',1)]:
        for s in (1234200,1234201,1234202):
            credits=[]
            scores=raw['depth2'][f'{name}-{s}']
            for i,high in keep:
                a,b=scores[i]
                credits.append(.5 if a==b else float((a>b)==(high>0)))
            diff+=weight*np.array(credits)/3
            rate=result['depth2']['natural']['rates'][name]['agreement_by_seed'][s-1234200]
            assert np.isclose(np.mean(credits),rate)
    rng=np.random.default_rng(exp.BOOT)
    sampled=[]
    for _ in range(100):
        draw=rng.integers(len(keep),size=(100,len(keep)))
        sampled.extend(np.take(diff,draw).mean(axis=1))
    effect=result['depth2']['natural']['effects']['deep_control-previous_control']
    assert np.isclose(diff.mean(),effect['agreement'])
    np.testing.assert_allclose(np.quantile(sampled,[.025,.975]),effect['paired95'],atol=1e-12)
    assert len(keep)==result['depth2']['natural']['eligible']
    print('Primary two-ply estimate, interval and export hashes reproduced.')


if __name__=='__main__':
    plan=read(exp.OUT/'plan.json.gz')
    assert sha(exp.OUT/'plan.json.gz')==exp.pilot.load(exp.OUT/'selection.json')['plan']
    audit_plan(plan)
    if sys.argv[1:]!=['--plan-only']:
        data=exp.OUT/'labels.json.gz'
        assert sha(data)==exp.pilot.load(exp.OUT/'label-summary.json')['labels']
        rows=read(data)
        seconds=audit_labels(plan,rows)
        audit_results(rows)
        print('Sum of individual teacher search-wall seconds:',round(seconds,2))
