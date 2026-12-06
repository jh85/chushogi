"""Fit and evaluate both widths on the frozen expanded corpus, with epoch-level restart."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

import double_games642 as sources
import duration642 as previous
import duration_audit642 as loss_audit
from common import manifest, save, sha

train,grade = previous.train,previous.grade
ROOT,RUN,OUT = sources.ROOT,sources.RUN,sources.OUT
OLD = previous.OUT
EPOCHS,WIDTHS,SEEDS = previous.EPOCHS,previous.WIDTHS,train.SEEDS
BOOT = 1674200
read = sources.read


def material_for(ids,original):
    table = torch.tensor(np.r_[0,original[:-1,0]].astype(np.float32)/256)
    return (table[ids.abs()]*ids.sign()).sum(-1).clamp(-128,128)*(-float(original[-1,0])*100/128)


def prepare():
    os.chdir(ROOT)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta,original,old,old_material,rows,val_ids = train.control.prepare()
    cfg = previous.source_config()
    if train.settings(meta,old,old_material)!=cfg:
        raise ValueError('original tensors or training settings changed')
    summary = read(OUT/'label-summary.json')
    archive = OUT/'labels.json.gz'
    if sha(archive)!=summary['labels'] or sha(OUT/'roots.json.gz')!=read(OUT/'freeze/config.json')['roots']:
        raise ValueError('expanded corpus changed')
    new = sources.sibling.read_archive(archive)
    new_seeds = [r['seed'] for r in new]
    earlier = sources.earlier
    old_seeds = [r['seed'] for p in (earlier.BROAD,earlier.EARLIER,earlier.DEEP)
                 for r in sources.sibling.read_archive(p) if r['split']=='train']
    if len(set(old_seeds))!=sources.GAMES or len(set(new_seeds))!=sources.GAMES or set(new_seeds)&set(old_seeds):
        raise ValueError('incorrect source-game count or overlapping trajectories')
    def keys(records):
        return {sources.key(v['sfen']) for r in records for v in [r,*r['children']]}
    if keys(new)&keys(rows) or set(new_seeds)&{r['seed'] for r in rows}:
        raise ValueError('new training input in validation')
    added = train.base.fit.dataset(new)
    length = max(old[0].shape[-1],added[0].shape[-1])
    ids = torch.cat([F.pad(t,(0,length-t.shape[-1])) for t in (old[0],added[0])])
    data = (ids,torch.cat((old[1],added[1])),torch.cat((old[2],added[2])))
    material = material_for(ids,original)
    if not torch.equal(material[:len(old[0])],old_material) or added[2].sum().item()!=summary['ordinary_children']:
        raise ValueError('corrupted original material or new label mask')
    validation = train.base.fit.dataset(rows)
    if not np.array_equal(validation[0].numpy(),val_ids):
        raise ValueError('validation inputs changed')
    def contributing(seeds,mask):
        return len({s for s,active in zip(seeds,mask.any(-1).tolist(),strict=True) if active})
    def updates(mask):
        # A batch is skipped if it has no ordinary children. Count actual optimizer steps.
        active = mask.numpy().any(-1)
        counts = {}
        for seed in SEEDS:
            total,obs = 0,{}
            for ep in range(1,max(EPOCHS)+1):
                perm = np.random.default_rng([seed,ep-1]).permutation(len(active))
                total += sum(bool(active[perm[i:i+cfg['batch_roots']]].any())
                             for i in range(0,len(perm),cfg['batch_roots']))
                if ep in EPOCHS:
                    obs[str(ep)]=total
            counts[str(seed)]=obs
        return counts
    study = dict(data_config=sha(OUT/'config.json'),plan=sha(OUT/'freeze/config.json'),
        fit_driver=sha(__file__),loss_audit=sha(loss_audit.__file__),duration_driver=sha(previous.__file__),original_fit=sha(previous.ORIGINAL/'config.json'),
        earlier_curves=sha(OLD/'summary.json'),label_archive=sha(archive),seeds=list(SEEDS),epochs=list(EPOCHS),
        widths=list(WIDTHS),optimizer=cfg['optimizer'],batch_roots=cfg['batch_roots'],learning_rate=cfg['learning_rate'],
        ranking_weight=cfg['ranking_weight'],temperature_cp=cfg['temperature_cp'],cap_cp=cfg['cap_cp'],
        row_scale=cfg['row_scale'],readout_scale=cfg['readout_scale'],features='signed',bootstrap=BOOT,
        training_games=[len(set(old_seeds)),len(set(new_seeds))],
        effective_games=[contributing(old_seeds,old[2]),contributing(new_seeds,added[2])],
        root_counts=[len(old[0]),len(new)],ordinary_children=[int(old[2].sum()),int(added[2].sum())],
        tensors={k:train.tensor_hash(t) for k,t in zip(('ids','targets','active','material'),(*data,material),strict=True)},
        validation_tensors=[train.tensor_hash(t) for t in validation],optimizer_steps={'old':updates(old[2]),'new':updates(data[2])},
        cpu=cfg['cpu'],gpu='none',cores=list(train.CORES),torch=str(torch.__version__),numpy=np.__version__)
    return study,cfg,original,data,material,validation,material_for(validation[0],original),rows


def worker(seed):
    study,cfg,original,data,material,val,val_material,rows = prepare()
    if study!=read(OUT/'fit/config.json'):
        raise ValueError('fit protocol differs from registered data identity')
    train.RUN = previous.RUN = RUN
    for w in WIDTHS:
        tag = train.name(w,seed)
        dest = OUT/tag
        dest.mkdir(exist_ok=True)
        for ep in EPOCHS:
            stage = RUN/f'epoch-{ep:02d}'
            network = stage/(tag+'.nnue')
            observation = dest/f'epoch-{ep:02d}.json'
            if observation.is_file():
                record = read(observation)
                if record['network']!=sha(network) or record['protocol']!=sha(OUT/'fit/config.json'):
                    raise ValueError('completed observation changed')
                continue
            train.OUT = stage
            if w==16:
                ck = previous.narrow_stage(stage,seed,ep,cfg,original,data,material)
            else:
                train.fit_one(w,seed,dict(cfg,epochs=ep),original,data,material)
                ck = torch.load(RUN/tag/'last.pt',weights_only=True,map_location='cpu')
            if ck['epoch']!=ep:
                raise ValueError('checkpoint and scheduled observation differ')
            metrics = [previous.losses(ck,d,m,cfg) for d,m in [(data,material),(val,val_material)]]
            os.chdir(grade.build_dir(w))
            native = train.control.cpp_scores(network,rows)
            os.chdir(ROOT)
            if not np.array_equal(native,grade.integer_scores(network,w,val[0].numpy())):
                raise ValueError('native and independent integer inference differ')
            grouped = grade.static_metrics(rows,native,cfg['temperature_cp'])
            sums = np.sum(list(grouped.values()),axis=0)
            extra = {}
            if w==1024 and ep in (8,32):
                audit = loss_audit.totals(RUN/tag/'last.pt',val,rows,original,cfg)
                if abs(loss_audit.pooled(audit.sum(0),cfg)-metrics[1]['pooled'])>1e-6:
                    raise ValueError('independent float validation objective differs')
                extra['float_loss_by_game'] = audit.tolist()
            save(observation,dict(**extra,width=w,epoch=ep,seed=seed,network=sha(network),protocol=sha(OUT/'fit/config.json'),
                 training=metrics[0],validation=metrics[1],native_mae=sums[2]/sums[3],
                 native_ordering=sums[0]/sums[1],by_game=grouped,fit_seconds=ck['seconds']))
            print(tag,ep,'validation',metrics[1]['pooled'],'native MAE',sums[2]/sums[3],flush=True)


def compare(terms):
    # Each term is (coefficient, corpus directory, width, epoch).
    games = None
    delta = denom = None
    for coefficient,folder,w,ep in terms:
        sets = [read(folder/train.name(w,s)/f'epoch-{ep:02d}.json')['by_game'] for s in SEEDS]
        keys = sorted(sets[0],key=int)
        if any(sorted(group,key=int)!=keys for group in sets) or games is not None and games!=keys:
            raise ValueError('unpaired validation games')
        games = keys
        sums = np.mean([[group[k] for k in keys] for group in sets],axis=0)
        if denom is None:
            denom = sums[:,[3,1]]
            delta = np.zeros_like(denom)
        elif not np.array_equal(denom,sums[:,[3,1]]):
            raise ValueError('different eligible validation examples')
        delta += coefficient*sums[:,[2,0]]
    ix = np.random.default_rng(BOOT).integers(len(games),size=(10000,len(games)))
    means = delta.sum(axis=0)/denom.sum(axis=0)
    intervals = np.quantile(delta[ix].sum(axis=1)/denom[ix].sum(axis=1),[.025,.975],axis=0)
    return {name:dict(delta=means[i],paired95=intervals[:,i].tolist()) for i,name in enumerate(('mae','ordering'))}


def summarize():
    curves = {}
    for w in WIDTHS:
        curve = []
        for ep in EPOCHS:
            stats = [read(OUT/train.name(w,s)/f'epoch-{ep:02d}.json') for s in SEEDS]
            metrics = {group:{k:float(np.mean([r[group][k] for r in stats])) for k in ('pooled','bce','rank')}
                       for group in ('training','validation')}
            curve.append(dict(epoch=ep,**metrics,**{k:float(np.mean([s[k] for s in stats]))
                for k in ('native_mae','native_ordering')}))
        curves[str(w)]=curve
    contrasts = {'primary':compare([(1,OUT,1024,32),(-1,OUT,1024,8),(-1,OLD,1024,32),(1,OLD,1024,8)]),
                 'expanded_wide_minus_narrow_e32':compare([(1,OUT,1024,32),(-1,OUT,16,32)])}
    for w in WIDTHS:
        for ep,old_ep in [(8,8),(32,32),(8,16),(16,32)]:
            contrasts[f'w{w}_new{ep}_old{old_ep}']=compare([(1,OUT,w,ep),(-1,OLD,w,old_ep)])
        contrasts[f'w{w}_expanded_32_minus_8']=compare([(1,OUT,w,32),(-1,OUT,w,8)])
    save(OUT/'summary.json',dict(config=sha(OUT/'fit/config.json'),curves=curves,contrasts=contrasts))
    print('All 48 expanded-corpus checkpoints graded. Primary contrast:',contrasts['primary'],flush=True)


def dispatch(seed):
    with (RUN/f'seed-{seed}.log').open('a') as log:
        subprocess.run(['taskset','-c',str(train.CORES[SEEDS.index(seed)]),sys.executable,'-u',
                        str(Path(__file__).resolve()),'--worker',str(seed)],cwd=ROOT,
                       stdout=log,stderr=subprocess.STDOUT,check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker',type=int,choices=SEEDS)
    a = p.parse_args()
    if a.worker is not None:
        with (RUN/f'worker-{a.worker}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            worker(a.worker)
        return
    with (RUN/'fit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        study,*_ = prepare()
        manifest(OUT/'fit',study)
        for ep in EPOCHS:
            manifest(RUN/f'epoch-{ep:02d}',study)
        with ThreadPoolExecutor(len(SEEDS)) as pool:
            list(pool.map(dispatch,SEEDS))
        summarize()
        objective_check = ROOT/'research/diagnostics/double_games_loss642.py'
        for command in ('original','compare'):
            subprocess.run(['taskset','-c',str(train.CORES[0]),sys.executable,'-u',
                            str(objective_check),command],cwd=ROOT,check=True)


if __name__=='__main__':
    main()
