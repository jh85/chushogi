"""Confirm one development-selected epoch on game-disjoint teacher-642 labels."""
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import subprocess

import numpy as np
import torch

import nonlinear_early642 as fit
import nonlinear_early_panel642 as panel
from common import save, sha

base, match, read = fit.base, fit.match, fit.read


def counts(rows, cp, temperature):
    groups = defaultdict(lambda:np.zeros(4))
    for r,scores in zip(rows,cp,strict=True):
        g = groups[r['seed']]
        ordinary = [(c,v) for c,v in zip(r['children'],scores,strict=True) if panel.data.ordinary(c)]
        for c,v in ordinary:
            expected = 1/(1+np.exp(-v/temperature))
            g[2:] += [abs(expected-c['labels']['256']['points']),1]
        for (c,v),(d,u) in combinations(ordinary,2):
            low,high = [c['labels'][k]['points']-d['labels'][k]['points'] for k in ('64','256')]
            if abs(low)>=.01 and high!=0:
                g[:2] += [(1+np.sign(high*(v-u)))/2,1]
    return {str(s):v.tolist() for s,v in sorted(groups.items())}


def estimates(groups,cfg):
    keys = sorted(groups['selected'][0],key=int)
    rates,matrices = {},{}
    for label,obs in groups.items():
        if any(sorted(g,key=int)!=keys for g in obs):
            raise ValueError('Unpaired source games')
        matrix = np.array([[g[k] for k in keys] for g in obs])
        den = matrix[:,:,[1,3]]
        if not np.all(den==den[:1]):
            raise ValueError('Training seeds have different sample counts')
        pooled = matrices[label] = matrix.mean(axis=0)
        total = pooled.sum(0)
        by_seed = matrix.sum(1)
        rates[label] = dict(ordering_pct=100*total[0]/total[1],mae_pp=100*total[2]/total[3],
                ordering_pct_by_seed=(100*by_seed[:,0]/by_seed[:,1]).tolist(),
                mae_pp_by_seed=(100*by_seed[:,2]/by_seed[:,3]).tolist())
    chosen = matrices['selected']
    denominator = chosen[:,[1,3]]
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    ix = rng.integers(len(keys),size=(cfg['resamples'],len(keys)))
    changes = {}
    for arm,ref in matrices.items():
        if arm=='selected':
            continue
        if not np.array_equal(denominator,ref[:,[1,3]]):
            raise ValueError('Arms have different sample counts')
        delta = 100*(chosen-ref)[:,[0,2]]
        ci = np.quantile(delta[ix].sum(1)/denominator[ix].sum(1),[.025,.975],axis=0)
        changes[arm] = {name:dict(delta_pp=delta[:,i].sum()/denominator[:,i].sum(),paired95_pp=ci[:,i].tolist())
                        for i,name in enumerate(('ordering','mae'))}
    return dict(rates=rates,selected_minus=changes,games=len(keys),
                games_with_comparisons=int((denominator[:,0]>0).sum()),
                eligible_pairs=int(denominator[:,0].sum()),ordinary_children=int(denominator[:,1].sum()))


def audit_inputs(train_ids, dev, rows):
    # Cross-check the inputs actually presented to the optimizer, including the
    # adapted two-child rows, independently of plan-time SFEN exclusions.
    training = set()
    for ids in train_ids.flatten(0,1).tolist():
        counts = Counter()
        for i in ids:
            if i:
                counts[abs(i)] += 1 if i>0 else -1
        effective = tuple(sorted((k,v) for k,v in counts.items() if v))
        if effective:
            training.add(hashlib.sha256(repr(effective).encode()).digest())
    def keys(records):
        return {panel.key(c['sfen']) for r in records for c in [r,*r['children']]}
    development, confirmation = keys(dev),keys(rows)
    if training & confirmation or development & confirmation or len(confirmation)!=4*len(rows):
        raise ValueError('Confirmation NNUE input leakage')
    if {r['seed'] for r in dev} & {r['seed'] for r in rows}:
        raise ValueError('Development game in confirmation')
    return dict(training_tensor_inputs=len(training),development_inputs=len(development),
                confirmation_inputs=len(confirmation),confirmation_overlaps=0)


def grade():
    cfg = read(fit.OUT/'config.json')
    selection = read(fit.OUT/'selection/config.json')
    if cfg!=fit.protocol() or selection!=fit.selection():
        raise ValueError('Selection or fit changed')
    dest = fit.OUT/'panel'
    audit = read(dest/'labels.json')
    frozen = read(dest/'freeze/config.json')
    if (audit['freeze']!=sha(dest/'freeze/config.json') or frozen['protocol']!=sha(dest/'config.json')
            or frozen['roots']!=sha(dest/'roots.json.gz') or audit['labels']!=sha(dest/'labels.json.gz')
            or frozen['games']!=sha(dest/'source-games.json.gz') or audit['roots']!=sum(panel.QUOTAS)):
        raise ValueError('Confirmation input changed')
    rows = panel.sibling.read_archive(dest/'labels.json.gz')
    plan = panel.sibling.read_archive(dest/'roots.json.gz')
    if any(any(r[k]!=v for k,v in p.items()) for p,r in zip(plan,rows,strict=True)):
        raise ValueError('Confirmation labels differ from root plan')

    study,recipe,_,data,_,_,_,dev = base.fit.prepare()
    if study!=read(base.fit.OUT/'fit/config.json'):
        raise ValueError('Fit or development inputs changed')
    overlap = audit_inputs(data[0],dev,rows)
    old = read(fit.rate.OUT/'development-counts.json')
    orig = base.read(fit.rate.OUT/'grading.json')
    if orig['development_counts']!=sha(fit.rate.OUT/'development-counts.json'):
        raise ValueError('Earlier grade changed')
    # Reproduce the published per-game counts with the same population-independent scorer.
    refseed = fit.SEEDS[0]
    dev_cp = match.natives(fit.net(refseed,32),dev)
    if counts(dev,dev_cp,recipe['temperature_cp'])!=old[str(refseed)]['slow']:
        raise ValueError('Scoring rule differs from the earlier experiment')
    x,y,active = base.train.base.fit.dataset(rows)
    by = {k:[] for k in ('selected','slow32','original32','initial')}
    native, loss = {},defaultdict(list)
    for s in fit.SEEDS:
        for arm,path,expected in [
            ('selected',fit.net(s,selection['chosen']),selection['exports'][str(s)]),
            ('slow32',fit.net(s,32),cfg['endpoints'][str(s)]),
            ('original32',match.SNAP/f'nonlinear-{s}.nnue',orig['controls'][str(s)]['network']),
            ('initial',fit.net(s,0),read(fit.OUT/f'curve-{s}.json')['curve']['0']['network'])]:
            if sha(path)!=expected:
                raise ValueError('Wrong frozen export')
            cp = match.natives(path,rows)
            if not np.array_equal(cp,base.integer_scores(path,x.numpy())[0]):
                raise ValueError('Native/integer mismatch on confirmation')
            by[arm].append(counts(rows,cp,recipe['temperature_cp']))
            b,r,w = base.objective(torch.tensor(cp,dtype=torch.float32),y,active,recipe)
            loss[arm].append(float(b.double().mean()+recipe['ranking_weight']*r.double().sum()/w.double().sum()))
            if arm=='selected':
                native[str(s)] = subprocess.check_output([match.SNAP/'ab-tests',path],cwd=match.SNAP,text=True).strip()
    if any(ob!=by['initial'][0] for ob in by['initial']):
        raise ValueError('Initialization differs across seeds')
    summary = estimates(by,cfg)
    if summary['ordinary_children']!=audit['ordinary'] or summary['games']!=audit['games']:
        raise ValueError('Unexpected confirmation population')
    save(fit.OUT/'confirmation-counts.json',by)
    summary.update(grader=sha(__file__),protocol=sha(fit.OUT/'config.json'),input_audit=overlap,
        selection=sha(fit.OUT/'selection/config.json'),panel=sha(dest/'labels.json'),chosen=selection['chosen'],
        counts=sha(fit.OUT/'confirmation-counts.json'),native_positions=len(rows)*3,native_checks=native,
        native_combined_loss={k:np.mean(v) for k,v in loss.items()})
    save(fit.OUT/'confirmation.json',summary)
    print('Selected epoch',selection['chosen'],'versus 32:',summary['selected_minus']['slow32'],flush=True)


if __name__=='__main__':
    grade()
