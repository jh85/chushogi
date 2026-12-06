"""Independently audit the float validation objective at the wide learning-curve endpoints."""
from pathlib import Path
import os
import sys

import numpy as np
import torch
import duration_audit642 as audit
import double_games_fit642 as exp
from common import manifest,save,sha

OUT = exp.OUT/'loss-audit'
RUN = exp.RUN/'old-loss-replay'


def original():
    os.chdir(exp.ROOT)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta,prior,data,material,rows,_ = exp.train.control.prepare()
    cfg = exp.previous.source_config()
    if exp.train.settings(meta,data,material)!=cfg:
        raise ValueError('old inputs changed')
    validation = exp.train.base.fit.dataset(rows)
    RUN.mkdir(exist_ok=True)
    stage = RUN/'epoch-08'
    manifest(stage,dict(reference=sha(exp.OLD/'summary.json'),purpose='recover original width-1024 epoch-8 float losses'))
    manifest(OUT,dict(audit=sha(__file__),reference=sha(audit.__file__),design=sha(exp.OUT/'config.json'),
        original_duration=sha(exp.OLD/'summary.json'),width=1024,epochs=[8,32],seeds=list(exp.SEEDS),
        bootstrap=exp.BOOT,resamples=10000,metric='supplementary wide float pooled loss interaction, paired by game'))
    exp.train.RUN,exp.train.OUT = RUN,stage
    records = {}
    for seed in exp.SEEDS:
        tag = exp.train.name(1024,seed)
        exp.train.fit_one(1024,seed,dict(cfg,epochs=8),prior,data,material)
        groups = {}
        for ep,folder in [(8,RUN),(32,exp.previous.RUN)]:
            ref = exp.read(exp.OLD/tag/f'epoch-{ep:02d}.json')
            if ep==8 and sha(stage/(tag+'.nnue'))!=ref['network']:
                raise ValueError('old epoch-8 replay failed byte comparison')
            groups[str(ep)] = audit.totals(folder/tag/'last.pt',validation,rows,prior,cfg)
            if abs(audit.pooled(groups[str(ep)].sum(0),cfg)-ref['validation']['pooled'])>1e-6:
                raise ValueError('old objective does not match the recorded loss')
        records[str(seed)]={k:v.tolist() for k,v in groups.items()}
    save(OUT/'original.json',dict(sorted_games=sorted({r['seed'] for r in rows}),by_seed=records))
    print('Verified old float losses and all three archived epoch-8 export hashes.',flush=True)


def compare():
    original = exp.read(OUT/'original.json')
    cfg = exp.read(exp.OUT/'fit/config.json')
    grouped = {}
    for ep in (8,32):
        grouped['old',ep]=np.mean([original['by_seed'][str(s)][str(ep)] for s in exp.SEEDS],axis=0)
        new = [exp.read(exp.OUT/exp.train.name(1024,s)/f'epoch-{ep:02d}.json') for s in exp.SEEDS]
        if any(sorted(map(int,r['by_game']))!=original['sorted_games'] for r in new):
            raise ValueError('incompatible validation groups')
        grouped['new',ep]=np.mean([r['float_loss_by_game'] for r in new],axis=0)
    groups = grouped['old',8]
    if any(a.shape!=groups.shape or not np.allclose(a[:,[1,3]],groups[:,[1,3]]) for a in grouped.values()):
        raise ValueError('held-out loss denominators differ')
    rng = np.random.default_rng(exp.BOOT)
    def deltas(scores):
        old=scores['old',32]-scores['old',8]
        new=scores['new',32]-scores['new',8]
        return np.array([old,new,new-old])
    point = deltas({k:audit.pooled(a.sum(0),cfg) for k,a in grouped.items()})
    draws = []
    for _ in range(100):
        ix=rng.integers(len(groups),size=(100,len(groups)))
        draws.append(deltas({k:audit.pooled(a[ix].sum(1),cfg) for k,a in grouped.items()}))
    bounds=np.quantile(np.concatenate(draws,axis=1),[.025,.975],axis=1)
    save(OUT/'summary.json',{k:dict(delta=point[i],paired95=bounds[:,i].tolist())
        for i,k in enumerate(('old_32_minus_8','new_32_minus_8','interaction'))})


if __name__=='__main__':
    if sys.argv[1:]==['original']:
        original()
    elif sys.argv[1:]==['compare']:
        compare()
    else:
        raise SystemExit('expected original or compare')
