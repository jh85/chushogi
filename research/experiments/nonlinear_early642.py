"""Replay the three reduced-rate fits, retain intermediate exports, and freeze an epoch."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

import nonlinear_rate_grade642 as grading
from common import manifest, save, sha

rate, base, match = grading.trial, grading.base, grading.match
NAME = 'nonlinear-early642'
RUN = base.ROOT/'research/runs'/NAME
OUT = base.ROOT/'research/results'/NAME
DESIGN = Path(__file__).with_name(NAME+'.md')
EPOCHS = (0,1,2,4,8,16,24,32)
SEEDS = rate.SEEDS
read = base.read


def net(seed, epoch):
    return RUN/f'seed-{seed}'/f'epoch-{epoch:02}.nnue'


def protocol():
    prior = read(rate.OUT/'grading.json')
    if (rate.protocol() != read(rate.OUT/'config.json') or prior['protocol'] != sha(rate.OUT/'config.json')
            or prior['grader'] != sha(grading.__file__)):
        raise ValueError('Reduced-rate reference changed')
    return dict(driver=sha(__file__),design=sha(DESIGN),prior=sha(rate.OUT/'grading.json'),
                training=prior['protocol'],epochs=list(EPOCHS),seeds=list(SEEDS),
                endpoints={s:v['network'] for s,v in prior['native_checks'].items()},
                confirmation_seed=1814200,confirmation_games=192,bootstrap_seed=1824200,resamples=20000)


def observe(model, original, seed, epoch, recipe, data, material, val, vmat, rows):
    path = net(seed,epoch)
    base.export(model,original,path)
    cp = match.natives(path,rows)
    if not np.array_equal(cp,base.integer_scores(path,val[0].numpy())[0]):
        raise ValueError('Native score mismatch on development data')
    groups = base.audit.grade.static_metrics(rows,cp,recipe['temperature_cp'])
    totals = np.sum(list(groups.values()),axis=0)
    return dict(network=sha(path),ordering=totals[0]/totals[1],mae_pp=100*totals[2]/totals[3],
                training=grading.pooled_loss(model,data,material,recipe),
                development=grading.pooled_loss(model,val,vmat,recipe))


def worker(seed):
    cfg = read(OUT/'config.json')
    if cfg != protocol():
        raise ValueError('Fit inputs changed')
    study, recipe, original, data, material, val, vmat, rows = base.fit.prepare()
    if study != read(base.fit.OUT/'fit/config.json'):
        raise ValueError('Training tensors changed')
    model = base.Mixer(original,seed)
    optimizer = torch.optim.Adam([{'params':[model.table,model.output]},
             {'params':[model.mixing,model.bias],'lr':rate.SLOW_RATE}],lr=recipe['learning_rate'])
    folder = net(seed,0).parent
    folder.mkdir(parents=True,exist_ok=True)
    checkpoint = folder/'last.pt'
    epoch, seconds, curve = 0, 0., {}
    identity = (sha(OUT/'config.json'),seed)
    if checkpoint.exists():
        ck = torch.load(checkpoint,weights_only=True,map_location='cpu')
        if ck['identity'] != identity:
            raise ValueError('Wrong replay checkpoint')
        epoch, seconds, curve = ck['epoch'],ck['seconds'],ck['curve']
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        if any(sha(net(seed,e))!=row['network'] for e,row in curve.items()):
            raise ValueError('Changed intermediate export')
    if epoch == 0:
        curve[0] = observe(model,original,seed,0,recipe,data,material,val,vmat,rows)
    for index in range(epoch,base.EPOCH):
        start = time.monotonic()
        order = np.random.default_rng([seed,index]).permutation(len(material))
        for i in range(0,len(order),recipe['batch_roots']):
            ix = order[i:i+recipe['batch_roots']]
            ids,y,active = (t[ix] for t in data)
            if not active.any():
                continue
            b,r,w = base.objective(model(ids,material[ix]),y,active,recipe)
            loss = b.mean()+recipe['ranking_weight']*r.sum()/w.sum().clamp(min=1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            base.audit.rescale(model.output,recipe['cap_cp']/100)
        seconds += time.monotonic()-start
        epoch = index+1
        if epoch in EPOCHS:
            obs = observe(model,original,seed,epoch,recipe,data,material,val,vmat,rows)
            curve[epoch] = {k:float(v) if k!='network' else v for k,v in obs.items()}
        # Store built-in numbers so weights_only resume works for every epoch.
        curve[0] = {k:float(v) if k!='network' else v for k,v in curve[0].items()}
        tmp = checkpoint.with_suffix('.tmp')
        torch.save(dict(identity=identity,epoch=epoch,seconds=seconds,curve=curve,
                        model=model.state_dict(),optimizer=optimizer.state_dict()),tmp)
        tmp.replace(checkpoint)
        print(seed,epoch,round(seconds,1),flush=True)
    if curve[32]['network'] != cfg['endpoints'][str(seed)]:
        raise ValueError('Epoch-32 replay differs from historical network')
    save(OUT/f'curve-{seed}.json',dict(protocol=identity[0],seed=seed,curve=curve,fit_seconds=seconds))


def dispatch(job):
    seed,core = job
    with (RUN/f'{seed}.log').open('a') as log:
        subprocess.run(['taskset','-c',str(core),sys.executable,'-u',str(Path(__file__).resolve()),
                        '--worker',str(seed)],cwd=base.ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)


def selection():
    digest = sha(OUT/'config.json')
    records = {s:read(OUT/f'curve-{s}.json') for s in SEEDS}
    for s,r in records.items():
        if r['seed']!=s or r['protocol']!=digest or any(
                sha(net(s,e))!=r['curve'][str(e)]['network'] for e in EPOCHS):
            raise ValueError('Invalid curve')
    means = {str(e):{k:np.mean([r['curve'][str(e)][k] for r in records.values()]) for k in
                  ('ordering','mae_pp','training','development')} for e in EPOCHS}
    chosen = min(EPOCHS[1:-1],key=lambda e:(-means[str(e)]['ordering'],means[str(e)]['development'],e))
    return dict(protocol=digest,chosen=chosen,means=means,curves={str(s):sha(OUT/f'curve-{s}.json') for s in SEEDS},
                exports={str(s):records[s]['curve'][str(chosen)]['network'] for s in SEEDS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',type=int,choices=SEEDS)
    args = parser.parse_args()
    if args.worker is not None:
        worker(args.worker)
        return
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'fit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest(OUT,protocol())
        with ThreadPoolExecutor(len(SEEDS)) as pool:
            list(pool.map(dispatch,zip(SEEDS,(2,3,4),strict=True)))
        result = selection()
        manifest(OUT/'selection',result)
        print('Selected epoch',result['chosen'])


if __name__ == '__main__':
    main()
