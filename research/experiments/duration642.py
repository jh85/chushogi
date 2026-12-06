"""Measure the original NNUE's learning curves and a matched continuation through epoch 32."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F
import independent_width642 as train
import independent_width_eval642 as grade
from common import manifest, save, sha

ROOT = train.ROOT
ORIGINAL, ARCHIVED = train.OUT, train.RUN
NAME = 'duration642'
OUT, RUN = ROOT/'research/results'/NAME, ROOT/'research/runs'/NAME
EPOCHS = (1,4,8,12,16,20,24,32)
WIDTHS = (1024,16)
BOOT = 1654200


def read(path):
    return json.loads(path.read_text())


def same_state(a,b):
    if isinstance(a,torch.Tensor):
        return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same_state(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):
        return len(a)==len(b) and all(same_state(x,y) for x,y in zip(a,b))
    return a==b


@torch.inference_mode()
def losses(ck,data,material,cfg):
    ids,targets,mask = data
    table,head = ck['table'],ck['head']
    left,right = zip(*train.base.fit.PAIRS)
    value_sum = rank_sum = weight_sum = 0.
    n = 0
    batch_losses = []
    for start in range(0,len(ids),cfg['batch_roots']):
        sl = slice(start,start+cfg['batch_roots'])
        x,y,active = ids[sl],targets[sl],mask[sl]
        if not active.any():
            continue
        hidden = (table[x.abs()]*x.sign().unsqueeze(-1)).sum(-2).clamp(-1,1)
        cp = material[sl]-100*(hidden@head)
        # Use double for the reported sums so reduction roundoff is negligible.
        value = F.binary_cross_entropy_with_logits((cp[active]/cfg['temperature_cp']).double(),
                                                    y[:,:,1][active].double(),reduction='sum').item()
        low,high = (y[:,left]-y[:,right]).unbind(-1)
        weight = (active[:,left]&active[:,right])*(low.abs()/.01).clamp(max=1)*torch.where(low*high>0,1.,.25)*(high!=0)
        rank = F.softplus(-high.sign()*(cp[:,left]-cp[:,right])/100)
        rank_num = (rank.double()*weight.double()).sum().item()
        weight_den = weight.double().sum().item()
        children = active.sum().item()
        batch_losses.append(value/children+cfg['ranking_weight']*rank_num/max(1.,weight_den))
        value_sum += value
        rank_sum += rank_num
        weight_sum += weight_den
        n += children
    bce,rank = value_sum/n,rank_sum/max(1.,weight_sum)
    return dict(pooled=bce+cfg['ranking_weight']*rank,bce=bce,rank=rank,children=n,rank_weight_sum=weight_sum,
                fixed_batch_mean=float(np.mean(batch_losses)))


def source_config():
    cfg = read(ORIGINAL/'config.json')
    original_checks = read(ORIGINAL/'grading/config.json')
    if sha(train.__file__)!=cfg['driver'] or sha(grade.__file__)!=original_checks['driver']:
        raise ValueError('original trainer or grader has changed')
    for w in WIDTHS:
        if sha(grade.build_dir(w)/'chushogi-ab')!=original_checks['binaries'][str(w)]['chushogi-ab']:
            raise ValueError('original native player has changed')
    return cfg


def narrow_stage(stage,seed,ep,cfg,original,data,material):
    # This earlier trainer exposes the same optimizer and objective without requiring
    # every intermediate export to equal the published epoch-16 control.
    base = train.base
    base.RUN = RUN/'narrow-checkpoints'
    base.RUN.mkdir(exist_ok=True)
    base.OUT = stage
    original_epochs = base.fit.EPOCHS
    try:
        base.fit.EPOCHS = ep
        base.train(data,material,original,16,2,seed,cfg['temperature_cp'])
    finally:
        base.fit.EPOCHS = original_epochs
    name = base.model_id(16,2,seed)
    ck = torch.load(base.RUN/(name+'.pt'),weights_only=True,map_location='cpu')
    legacy = base.read_net(stage/(name+'.nnue'),16)
    network = stage/(train.name(16,seed)+'.nnue')
    train.fine.export(network,legacy[:-1],legacy[-1,0],ck['head'].numpy())
    return ck


def worker(seed):
    cfg = source_config()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta,original,data,material,rows,_ = train.control.prepare()
    if train.settings(meta,data,material)!=cfg:
        raise ValueError('training tensors or original settings differ')
    validation = train.base.fit.dataset(rows)
    ids = validation[0]
    fixed = torch.tensor(np.r_[0,original[:-1,0]].astype(np.float32)/256)
    val_material = (fixed[ids.abs()]*ids.sign()).sum(-1).clamp(-128,128)
    val_material *= -float(original[-1,0])*100/128
    study = read(OUT/'config.json')
    # The archived trainer exposes run and export directories as module-level settings.
    # One working checkpoint advances across stages. Each stage keeps its own export.
    train.RUN = RUN
    for w in WIDTHS:
        tag = train.name(w,seed)
        dest = OUT/tag
        dest.mkdir(exist_ok=True)
        for ep in EPOCHS:
            observation = dest/f'epoch-{ep:02d}.json'
            stage = RUN/f'epoch-{ep:02d}'
            network = stage/(tag+'.nnue')
            if observation.exists():
                found = read(observation)
                if sha(network)!=found['network'] or found['protocol']!=sha(OUT/'config.json'):
                    raise ValueError('changed completed measurement')
                continue
            train.OUT = stage
            if w==16:
                ck = narrow_stage(stage,seed,ep,cfg,original,data,material)
            else:
                train.fit_one(w,seed,dict(cfg,epochs=ep),original,data,material)
                ck = torch.load(RUN/tag/'last.pt',weights_only=True,map_location='cpu')
            if ck['epoch']!=ep:
                raise ValueError('working checkpoint and stage out of sync')
            if ep==16:
                old = torch.load(ARCHIVED/tag/'last.pt',weights_only=True,map_location='cpu')
                if sha(network)!=study['epoch16'][tag] or not all(same_state(ck[k],old[k]) for k in ('table','head','optimizer')):
                    raise ValueError('failed to reproduce published fit and optimizer '+tag)
                del old
            by_split = [losses(ck,d,m,cfg) for d,m in ((data,material),(validation,val_material))]
            os.chdir(grade.build_dir(w))
            cp = train.control.cpp_scores(network,rows)
            os.chdir(ROOT)
            by_game = grade.static_metrics(rows,cp,cfg['temperature_cp'])
            values = np.array(list(by_game.values())).sum(axis=0)
            if ep==16:
                prior = read(ORIGINAL/'grading'/(tag+'.json'))
                if not np.array_equal(cp,np.array(prior['validation_cp'])):
                    raise ValueError('native scores differ from archive')
            save(observation,dict(tag=tag,epoch=ep,seed=seed,width=w,network=sha(network),protocol=sha(OUT/'config.json'),
                 training=by_split[0],validation=by_split[1],native_mae=values[2]/values[3],
                 native_ordering=values[0]/values[1],by_game=by_game,fit_cpu_seconds=ck.get('cpu_seconds')))
            print(tag,ep,by_split[0]['pooled'],by_split[1]['pooled'],flush=True)


def summarize():
    curves = {}
    for w in WIDTHS:
        curves[str(w)] = []
        for ep in EPOCHS:
            obs = [read(OUT/train.name(w,s)/f'epoch-{ep:02d}.json') for s in train.SEEDS]
            acc = {group:{k:float(np.mean([r[group][k] for r in obs])) for k in ('pooled','bce','rank','fixed_batch_mean')}
                   for group in ('training','validation')}
            curves[str(w)].append(dict(epoch=ep,**acc,**{k:float(np.mean([r[k] for r in obs])) for k in ('native_mae','native_ordering')}))
    def games(w,ep):
        obs = [read(OUT/train.name(w,s)/f'epoch-{ep:02d}.json')['by_game'] for s in train.SEEDS]
        keys = sorted(obs[0],key=int)
        if any(set(o)!=set(keys) for o in obs):
            raise ValueError('incompatible per-game observations')
        return keys,np.mean([[o[k] for k in keys] for o in obs],axis=0)
    comparisons = {}
    for (a,e),(b,f) in [((1024,16),(1024,32)),((16,16),(16,32)),((16,32),(1024,32))]:
        ka,x = games(a,e)
        kb,y = games(b,f)
        if ka!=kb or not np.array_equal(x[:,[1,3]],y[:,[1,3]]):
            raise ValueError('unpaired development observations')
        indices = np.random.default_rng(BOOT).integers(len(x),size=(10000,len(x)))
        metrics = {}
        for key,c,d in [('native_ordering',0,1),('native_mae',2,3)]:
            delta = (y[:,c]-x[:,c])
            bootstrap = delta[indices].sum(1)/x[:,d][indices].sum(1)
            metrics[key]=dict(delta=delta.sum()/x[:,d].sum(),paired95=np.quantile(bootstrap,[.025,.975]).tolist())
        comparisons[f'w{b}e{f}-w{a}e{e}'] = metrics
    save(OUT/'summary.json',dict(config=sha(OUT/'config.json'),execution=sha(OUT/'execution'/'config.json'),curves=curves,comparisons=comparisons))
    print('Completed learning curves for both widths and all three seeds.',flush=True)


def dispatch(seed):
    with (RUN/f'seed-{seed}.log').open('a') as log:
        subprocess.run(['taskset','-c',str(train.CORES[train.SEEDS.index(seed)]),sys.executable,'-u',str(Path(__file__).resolve()),
                        '--worker',str(seed)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',type=int,choices=train.SEEDS,help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.worker is not None:
        with (RUN/f'worker-{args.worker}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            worker(args.worker)
        return
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'study.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg = source_config()
        study = dict(driver=sha(__file__),design=sha(Path(__file__).with_name(NAME+'.md')),earlier=sha(ORIGINAL/'config.json'),
                     width_grading=sha(ORIGINAL/'grading/config.json'),widths=list(WIDTHS),epochs=list(EPOCHS),seeds=list(train.SEEDS),
                     optimizer_rate=cfg['learning_rate'],cores=list(train.CORES),bootstrap=BOOT,epoch16={})
        for w in WIDTHS:
            for seed in train.SEEDS:
                tag = train.name(w,seed)
                digest = read(ORIGINAL/(tag+'.json'))['sha256']
                if digest!=sha(ORIGINAL/(tag+'.nnue')):
                    raise ValueError('archived export differs')
                study['epoch16'][tag] = digest
        # The width-1024 replay was sealed with this earlier driver. Its narrow arm
        # stopped at the legacy epoch-16-only assertion. Preserve those measured
        # checkpoints and register the control-only correction separately.
        first_driver = 'bba56730965198cac3fe2bda4eccdc4d6d73a5643cbd86a733da68105dc9136f'
        if (OUT/'config.json').is_file() and read(OUT/'config.json').get('driver')==first_driver:
            study['driver'] = first_driver
        manifest(OUT,study)
        manifest(OUT/'execution',dict(driver=sha(__file__),study=sha(OUT/'config.json'),
                                       narrow_trainer=sha(train.base.__file__)))
        for ep in EPOCHS:
            stage = RUN/f'epoch-{ep:02d}'
            manifest(stage,study)
        with ThreadPoolExecutor(len(train.SEEDS)) as pool:
            list(pool.map(dispatch,train.SEEDS))
        summarize()


if __name__=='__main__':
    main()
