"""Test a doubled residual bound at width 1,024 using the original threshold projection."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

import channel_use642 as audit
from common import save, manifest, sha

fit, train, ROOT = audit.fit, audit.train, audit.ROOT
OUT, RUN = audit.OUT/'double-cap', audit.RUN/'double-cap'
BOOT = 1764200
CORES = (2,4,6)


def protocol():
    return dict(driver=sha(__file__), control=sha(audit.OUT/'config.json'), width=1024, cap_factor=2,
                cap_cp=568.75, projection='original Euclidean L1', epoch=32, seeds=list(audit.SEEDS),
                primary='exported teacher-value MAE versus original at epoch 32',
                cores=list(CORES), bootstrap=BOOT, resamples=10000, validation='previously used 204 development games')


def worker(seed):
    study,cfg,original,data,material,val,vmat,rows = fit.prepare()
    if study != fit.read(fit.OUT/'fit/config.json') or fit.read(OUT/'config.json')!=protocol():
        raise ValueError('Reference data or protocol changed')
    cfg = dict(cfg,epochs=32,cap_cp=cfg['cap_cp']*2)
    if cfg['cap_cp'] != protocol()['cap_cp']:
        raise ValueError('Unexpected cap')
    tag = train.name(1024,seed)
    train.RUN,train.OUT = RUN,RUN/'exports'
    with patch.object(train.fine,'RESIDUAL_BUDGET',2*train.fine.RESIDUAL_BUDGET):
        train.fit_one(1024,seed,cfg,original,data,material)
        ck,digest = audit.checkpoint(RUN,1024,seed)
        path = train.OUT/(tag+'.nnue')
        cp = audit.native(path,1024,rows,val[0])
        head = np.frombuffer(path.read_bytes(),dtype='<i2',offset=18).reshape(-1,1024)[-1,1:]
        if not np.array_equal(head,train.fine.residual_weights(ck['head'].numpy())):
            raise ValueError('Export mismatch')
    grouped = audit.grade.static_metrics(rows,cp,cfg['temperature_cp'])
    sums = np.array(list(grouped.values())).sum(0)
    save(OUT/(tag+'.json'),dict(protocol=sha(OUT/'config.json'),network=sha(path),checkpoint=digest,
         seed=seed,by_game=grouped,integer_nonzero=int(np.count_nonzero(head)),
         realized_cap_cp=np.abs(head.astype(int)).sum().item()*100/train.fine.OUTPUT_SCALE,
         mae_pp=100*sums[2]/sums[3],ordering=sums[0]/sums[1],
         training=fit.previous.losses(ck,data,material,cfg),validation=fit.previous.losses(ck,val,vmat,cfg),
         bound=audit.capacity_bound(val,vmat,cfg),fit_seconds=ck['seconds']))


def run_seed(seed):
    with (RUN/f'{seed}.log').open('a') as log:
        subprocess.run(['taskset','-c',str(CORES[audit.SEEDS.index(seed)]),sys.executable,'-u',
                        str(Path(__file__).resolve()),str(seed)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)


def main():
    stage = RUN/'exports'
    stage.mkdir(parents=True,exist_ok=True)
    with (RUN/'fit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest(OUT,protocol())
        manifest(stage,protocol())
        with ThreadPoolExecutor(len(audit.SEEDS)) as pool:
            list(pool.map(run_seed,audit.SEEDS))
        names=[train.name(1024,s) for s in audit.SEEDS]
        probe=[fit.read(OUT/(n+'.json')) for n in names]
        control=[fit.read(audit.OUT/('original-'+n+'.json')) for n in names]
        keys=sorted(control[0]['by_game'],key=int)
        def aggregate(records):
            return np.mean([[r['by_game'][k] for k in keys] for r in records],axis=0)
        x,y=aggregate(probe),aggregate(control)
        if not np.array_equal(x[:,[1,3]],y[:,[1,3]]) or len(x)!=204:
            raise ValueError('Invalid denominator')
        den=x[:,[3,1]]
        diff=(x-y)[:,[2,0]]*100
        ix=np.random.default_rng(BOOT).integers(len(x),size=(10000,len(x)))
        ci=np.quantile(diff[ix].sum(1)/den[ix].sum(1),[.025,.975],axis=0)
        save(OUT/'summary.json',dict(protocol=sha(OUT/'config.json'),active=[r['integer_nonzero'] for r in probe],
             training=float(np.mean([r['training']['pooled'] for r in probe])),
             validation=float(np.mean([r['validation']['pooled'] for r in probe])),
             mae_pp=float(np.mean([r['mae_pp'] for r in probe])), ordering=float(np.mean([r['ordering'] for r in probe])),
             cap_cp=[r['realized_cap_cp'] for r in probe], bound=probe[0]['bound'],
             changes={k:[diff[:,i].sum()/den[:,i].sum(),*ci[:,i]] for i,k in enumerate(('mae_pp','ordering_pp'))}))


if __name__=='__main__':
    if len(sys.argv)==2:
        worker(int(sys.argv[1]))
    else:
        main()
