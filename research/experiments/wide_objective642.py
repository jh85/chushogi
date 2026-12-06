"""Paired ranking-weight ablation for the 1,024-channel expanded-data NNUE."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

import double_games_fit642 as expanded
from common import manifest, revision, save, sha

ROOT, train, grade = expanded.ROOT, expanded.train, expanded.grade
NAME = 'wide-objective642'
OUT, RUN = ROOT/'research/results'/NAME, ROOT/'research/runs'/NAME
WEIGHTS = {'value':0., 'joint':.1}
CORES = {'value':(2,4,6), 'joint':train.CORES}
WIDTH, ENDPOINT = 1024, 32
EPOCHS, SEEDS = expanded.EPOCHS, expanded.SEEDS
read = expanded.read


def calibration(rows, scores, temperature):
    counts = np.zeros(10,dtype=int)
    predicted, targets = np.zeros(10), np.zeros(10)
    for row,group in zip(rows,scores,strict=True):
        for child,cp in zip(row['children'],group,strict=True):
            if train.base.fit.ordinary(child):
                p = 1/(1+np.exp(-cp/temperature))
                i = min(9,int(p*10))
                counts[i] += 1
                predicted[i] += p
                targets[i] += child['labels']['256']['points']
    if counts.sum()!=1069:
        raise ValueError('changed calibration population')
    d = predicted-targets
    return dict(signed_bias=d.sum()/counts.sum(),binned_error=np.abs(d).sum()/counts.sum(),
                counts=counts.tolist(),predicted_sums=predicted.tolist(),target_sums=targets.tolist())


def protocol():
    prior_file = expanded.OUT/'fit/config.json'
    prior = read(prior_file)
    if prior['ranking_weight']!=WEIGHTS['joint'] or list(EPOCHS)!=prior['epochs']:
        raise ValueError('reference arm or schedule changed')
    return dict(design=sha(Path(__file__).with_name(NAME+'.md')),driver=sha(__file__),
                revision=revision(),corpus_config=sha(prior_file),archive=sha(expanded.OUT/'summary.json'),
                native=sha(grade.build_dir(WIDTH)/'chushogi-ab'),trainer=sha(train.__file__),
                grader=sha(grade.__file__),width=WIDTH,weights=WEIGHTS,endpoint=ENDPOINT,epochs=list(EPOCHS),
                seeds=list(SEEDS),bootstrap_seed=expanded.BOOT,resamples=10000,
                cores={k:list(v) for k,v in CORES.items()},threads_per_fit=1,gpu='none',cpu=prior['cpu'])


def worker(arm,seed):
    study,cfg,original,data,material,val,val_material,rows = expanded.prepare()
    if study!=read(expanded.OUT/'fit/config.json') or protocol()!=read(OUT/'config.json'):
        raise ValueError('frozen experiment inputs changed')
    tag = train.name(WIDTH,seed)
    dest = OUT/arm/tag
    dest.mkdir(parents=True,exist_ok=True)
    train.RUN = RUN/arm
    for ep in EPOCHS:
        train.OUT = RUN/arm/f'epoch-{ep:02d}'
        network = train.OUT/(tag+'.nnue')
        obs = dest/f'epoch-{ep:02d}.json'
        if obs.exists():
            rec = read(obs)
            if rec['network']!=sha(network) or rec['protocol']!=sha(OUT/'config.json'):
                raise ValueError('changed previously graded export')
            continue
        train.fit_one(WIDTH,seed,dict(cfg,epochs=ep,ranking_weight=WEIGHTS[arm]),original,data,material)
        ckpath = train.RUN/tag/'last.pt'
        ck = torch.load(ckpath,weights_only=True,map_location='cpu')
        if ck['epoch']!=ep:
            raise ValueError('checkpoint out of sequence')
        # Use the same 0.1 reference objective in both reports so these scores are comparable.
        fit,valid = [expanded.previous.losses(ck,d,m,cfg) for d,m in [(data,material),(val,val_material)]]
        os.chdir(grade.build_dir(WIDTH))
        try:
            cp = train.control.cpp_scores(network,rows)
        finally:
            os.chdir(ROOT)
        if not np.array_equal(cp,grade.integer_scores(network,WIDTH,val[0].numpy())):
            raise ValueError('independent integer inference disagrees with native player')
        by_game = grade.static_metrics(rows,cp,cfg['temperature_cp'])
        sums = np.sum(list(by_game.values()),axis=0)
        rec = dict(arm=arm,seed=seed,epoch=ep,network=sha(network),protocol=sha(OUT/'config.json'),
                   training=fit,validation=valid,by_game=by_game,native_mae=sums[2]/sums[3],
                   native_ordering=sums[0]/sums[1],native_calibration=calibration(rows,cp,cfg['temperature_cp']),
                   fit_seconds=ck['seconds'],fit_cpu_seconds=ck['cpu_seconds'])
        if ep==ENDPOINT:
            totals = expanded.loss_audit.totals(ckpath,val,rows,original,cfg)
            a = totals.sum(0)
            if abs(a[0]/a[1]-valid['bce'])>1e-6 or abs(a[2]/a[3]-valid['rank'])>1e-6:
                raise ValueError('independent endpoint float loss disagrees')
            rec['float_loss_by_game'] = totals.tolist()
        if arm=='joint':
            previous = read(expanded.OUT/tag/obs.name)
            if any(rec[k]!=previous[k] for k in ('network','training','validation','by_game')):
                raise ValueError(f'published control differs for {tag}, epoch {ep}')
            if ep==ENDPOINT:
                archived = torch.load(expanded.RUN/tag/'last.pt',weights_only=True,map_location='cpu')
                if not all(expanded.previous.same_state(ck[k],archived[k]) for k in ('table','head','optimizer')):
                    raise ValueError('published endpoint weights or Adam state changed')
        save(obs,rec)
        print(arm,tag,ep,rec['native_mae'],rec['native_ordering'],flush=True)


def summarize():
    curves = {}
    for arm in WEIGHTS:
        curves[arm] = []
        for ep in EPOCHS:
            obs = [read(OUT/arm/train.name(WIDTH,s)/f'epoch-{ep:02d}.json') for s in SEEDS]
            curve = {k:float(np.mean([r[k] for r in obs])) for k in ('native_mae','native_ordering')}
            for group in ('training','validation'):
                curve[group] = {k:float(np.mean([r[group][k] for r in obs])) for k in ('bce','rank','pooled')}
            curve['calibration'] = {k:float(np.mean([r['native_calibration'][k] for r in obs]))
                                    for k in ('signed_bias','binned_error')}
            curves[arm].append(dict(epoch=ep,**curve))
    comparisons = expanded.compare([(1,OUT/'value',WIDTH,ENDPOINT),(-1,OUT/'joint',WIDTH,ENDPOINT)])
    save(OUT/'summary.json',dict(protocol=sha(OUT/'config.json'),curves=curves,
                                endpoint_value_minus_joint=comparisons))
    print('All 48 checkpoints graded. Endpoint:',comparisons,flush=True)


def dispatch(job):
    arm,seed = job
    core = CORES[arm][SEEDS.index(seed)]
    with (RUN/f'{arm}-{seed}.log').open('a') as log:
        subprocess.run(['taskset','-c',str(core),sys.executable,'-u',str(Path(__file__).resolve()),
                        '--arm',arm,'--seed',str(seed)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=WEIGHTS)
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--status',action='store_true')
    args = p.parse_args()
    if args.status:
        for arm in WEIGHTS:
            print(arm,[(s,len(list((OUT/arm/train.name(WIDTH,s)).glob('epoch-*.json')))) for s in SEEDS],
                  'of',len(EPOCHS),'observations per seed')
        return
    if (args.arm is None)!=(args.seed is None):
        p.error('a worker requires both arm and seed')
    if args.arm is not None:
        with (RUN/f'{args.arm}-{args.seed}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            worker(args.arm,args.seed)
        return
    os.chdir(ROOT)
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'study.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg = protocol()
        manifest(OUT,cfg)
        for arm in WEIGHTS:
            for ep in EPOCHS:
                manifest(RUN/arm/f'epoch-{ep:02d}',dict(study=sha(OUT/'config.json'),arm=arm,weight=WEIGHTS[arm]))
        jobs = [(arm,s) for arm in WEIGHTS for s in SEEDS]
        with ThreadPoolExecutor(len(jobs)) as pool:
            list(pool.map(dispatch,jobs))
        summarize()


if __name__=='__main__':
    main()
