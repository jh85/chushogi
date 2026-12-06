"""Diagnose and test readout sparsity on the matched NNUE width-study exports."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

import double_games_fit642 as fit
from common import manifest, save, sha

train, grade, ROOT = fit.train, fit.grade, fit.ROOT
NAME = 'channel-use642'
OUT, RUN = ROOT/'research/results'/NAME, ROOT/'research/runs'/NAME
STAGE = RUN/'exports'
MATCH = ROOT/'research/results/search-budget642/equal-nodes/config.json'
SEEDS, WIDTHS = fit.SEEDS, fit.WIDTHS
read = fit.read


@torch.no_grad()
def rescale(head, radius):
    norm = head.abs().sum().item()
    if norm <= radius:
        return False
    head.mul_(radius/norm)
    return True


def identity():
    return dict(driver=sha(__file__), design=sha(Path(__file__).with_name(NAME+'.md')),
                fit=sha(fit.OUT/'fit/config.json'), match=sha(MATCH), seeds=list(SEEDS),
                widths=list(WIDTHS), bootstrap=1754200, resamples=10000, epoch=32)


def native(path, width, rows, ids):
    os.chdir(grade.build_dir(width))
    try:
        cp = train.control.cpp_scores(path, rows)
    finally:
        os.chdir(ROOT)
    if not np.array_equal(cp, grade.integer_scores(path, width, ids.numpy())):
        raise ValueError('Native and independent integer scores differ')
    return cp


def compact(path, seed):
    # Drop only columns with exactly zero integer readout; preserve all integer arithmetic.
    raw = path.read_bytes()
    weights = np.frombuffer(raw, dtype='<i2', offset=18).reshape(-1,1024)
    columns = np.r_[0, np.flatnonzero(weights[-1,1:])+1]
    if len(columns) > 16:
        raise ValueError('This export cannot be represented within width 16')
    packed = np.zeros((len(weights),16), dtype='<i2')
    packed[:,:len(columns)] = weights[:,columns]
    dest = STAGE/f'packed-s{seed}.nnue'
    dest.write_bytes(raw[:10] + (16).to_bytes(2,'little') + raw[12:18] + packed.tobytes())
    return dest


@torch.inference_mode()
def forward(ck, data, material, temperature):
    ids,y,active = data
    controller = ck['head']
    count = torch.count_nonzero(controller).item()
    cp, clipped = [], 0
    contributing = controller != 0
    for i in range(0,len(ids),32):
        x = ids[i:i+32]
        hidden = (ck['table'][x.abs()]*x.sign().unsqueeze(-1)).sum(-2)
        clipped += (hidden[active[i:i+32]][:,contributing].abs()>=1).sum().item()
        cp.append(material[i:i+32]-100*(hidden.clamp(-1,1)@controller))
    scores = torch.cat(cp)
    abshead = controller.abs()
    return scores, dict(float_nonzero=count, l1_float=abshead.sum().item(),
                        largest_share=float(abshead.max()/abshead.sum()),
                        clipped_fraction=clipped/(active.sum().item()*count),
                        float_mae_pp=100*(torch.sigmoid(scores[active]/temperature)-y[:,:,1][active]).abs().mean().item())


def capacity_bound(data, material, cfg):
    _,y,active = data
    y = y[:,:,1][active].double()
    m = material[active].double()
    temp, cap = cfg['temperature_cp'], cfg['cap_cp']
    lo,hi = [torch.sigmoid((m+v).clamp(-24000,24000)/temp) for v in (-cap,cap)]
    error = (lo-y).clamp_min(0)+(y-hi).clamp_min(0)
    return dict(children=len(y), outside_fraction=(error>0).double().mean().item(),
                oracle_mae_pp=100*error.mean().item(),
                prior_mae_pp=100*(torch.sigmoid(m.clamp(-24000,24000)/temp)-y).abs().mean().item())


def checkpoint(folder, width, seed):
    if width == 16:
        path = folder/'narrow-checkpoints'/f'w16-cap2-s{seed}.pt'
    else:
        path = folder/train.name(width,seed)/'last.pt'
    ck = torch.load(path, weights_only=True, map_location='cpu')
    if ck['epoch'] != 32:
        raise ValueError('Wrong checkpoint epoch')
    return ck, sha(path)


def worker(seed):
    if identity() != read(OUT/'config.json'):
        raise ValueError('Registered diagnostic changed')
    study,cfg,original,data,material,val,vmat,rows = fit.prepare()
    if study != read(fit.OUT/'fit/config.json'):
        raise ValueError('Training or validation data changed')
    source = read(MATCH)
    train.RUN = fit.previous.RUN = RUN
    train.OUT = STAGE
    for width in WIDTHS:
        tag = train.name(width,seed)
        for arm in ('original','rescaled'):
            directory = fit.RUN if arm=='original' else RUN
            path = (fit.RUN/'epoch-32' if arm=='original' else STAGE)/(tag+'.nnue')
            if arm == 'original':
                if sha(path) != source['files'][source['networks'][str(width)][str(seed)]]:
                    raise ValueError('Original export differs from scored match')
            else:
                with patch.object(train.base, 'project', rescale):
                    if width==16:
                        fit.previous.narrow_stage(STAGE,seed,32,cfg,original,data,material)
                    else:
                        train.fit_one(width,seed,dict(cfg,epochs=32),original,data,material)
            ck,ckhash = checkpoint(directory,width,seed)
            cp = native(path,width,rows,val[0])
            raw = np.frombuffer(path.read_bytes(),dtype='<i2',offset=18).reshape(-1,width)
            head = raw[-1,1:]
            if not np.array_equal(train.fine.residual_weights(ck['head'].numpy()),head):
                raise ValueError('Float and integer heads do not correspond')
            if not np.array_equal(raw[:-1,1:], np.rint(ck['table'][1:].numpy()*256).astype('<i2')):
                raise ValueError('Feature table differs from float checkpoint')
            pergame = grade.static_metrics(rows,cp,cfg['temperature_cp'])
            sums = np.array(list(pergame.values())).sum(0)
            float_cp, info = forward(ck,val,vmat,cfg['temperature_cp'])
            counts = np.abs(head.astype(float))
            times = ck['seconds']
            result = dict(network=sha(path), checkpoint=ckhash, protocol=sha(OUT/'config.json'),
                          seed=seed, arm=arm, width=width, fit_seconds=times,
                          integer_nonzero=int(np.count_nonzero(head)), by_game=pergame,
                          effective_channels=float(counts.sum()**2/(counts@counts)),
                          integer_mae_pp=float(100*sums[2]/sums[3]), ordering=float(sums[0]/sums[1]),
                          mean_abs_export_cp=float(np.abs(float_cp.numpy().clip(-24000,24000)-cp)[val[2].numpy()].mean()),
                          training=fit.previous.losses(ck,data,material,cfg),
                          validation=fit.previous.losses(ck,val,vmat,cfg), **info)
            if arm=='original':
                archive = read(fit.OUT/tag/'epoch-32.json')
                if (archive['by_game'] != pergame or abs(result['training']['pooled']-archive['training']['pooled'])>1e-7):
                    raise ValueError('Failed reproduction of historical observations')
                if width==1024:
                    dest = compact(path,seed)
                    if not np.array_equal(native(dest,16,rows,val[0]),cp):
                        raise ValueError('Packed width-16 native output differs')
                    result['packed'] = dict(sha256=sha(dest), equal_native_scores=cp.size, bytes=dest.stat().st_size)
            save(OUT/f'{arm}-{tag}.json',result)
            print(arm,tag,'active',result['integer_nonzero'],'MAE',result['integer_mae_pp'],flush=True)
    if seed==SEEDS[0]:
        save(OUT/'bounds.json', {name:capacity_bound(d,m,cfg) for name,d,m in
                                 [('train',data,material),('validation',val,vmat)]})


def dispatch(seed):
    with (RUN/f'{seed}.log').open('a') as log:
        subprocess.run(['taskset','-c',str(train.CORES[SEEDS.index(seed)]),sys.executable,'-u',
                        str(Path(__file__).resolve()),'--worker',str(seed)], cwd=ROOT,check=True,
                       stdout=log,stderr=subprocess.STDOUT)


def summarize():
    sets = {}
    for arm in ('original','rescaled'):
        for w in WIDTHS:
            sets[arm,w] = [read(OUT/f'{arm}-{train.name(w,s)}.json') for s in SEEDS]
    stats = {}
    for (arm,w),records in sets.items():
        item = {k:[r[k] for r in records] for k in ('integer_nonzero','float_nonzero','effective_channels')}
        for k in ('largest_share','clipped_fraction','integer_mae_pp','float_mae_pp','ordering','mean_abs_export_cp'):
            item[k]=float(np.mean([r[k] for r in records]))
        for split in ('training','validation'):
            item[split] = {k:float(np.mean([r[split][k] for r in records])) for k in ('pooled','bce','rank')}
        stats[f'{arm}-{w}']=item
    contrasts = {}
    keys = sorted(sets['original',16][0]['by_game'],key=int)
    rng = np.random.default_rng(identity()['bootstrap'])
    ix = rng.integers(len(keys),size=(10000,len(keys)))
    for a,b in [(('rescaled',w),('original',w)) for w in WIDTHS]+[
            ((arm,1024),(arm,16)) for arm in ('original','rescaled')]:
        def pooled(key):
            return np.mean([[r['by_game'][k] for k in keys] for r in sets[key]],axis=0)
        x,y = pooled(a),pooled(b)
        if not np.array_equal(x[:,[1,3]],y[:,[1,3]]) or len(keys)!=204:
            raise ValueError('Unpaired validation observations')
        diff = (x-y)[:,[2,0]]*100
        den = x[:,[3,1]]
        interval = np.quantile(diff[ix].sum(1)/den[ix].sum(1),[.025,.975],axis=0)
        contrasts[f'{a[0]}-{a[1]} minus {b[0]}-{b[1]}'] = dict(
            mae_pp=[diff[:,0].sum()/den[:,0].sum(),*interval[:,0]],
            ordering_pp=[diff[:,1].sum()/den[:,1].sum(),*interval[:,1]])
    progression = {ep:[read(fit.RUN/f'epoch-{ep:02d}'/(train.name(1024,s)+'.json'))['residual_nonzero']
                       for s in SEEDS] for ep in fit.EPOCHS}
    save(OUT/'summary.json',dict(protocol=sha(OUT/'config.json'),stats=stats,comparisons=contrasts,
                                 active_wide_by_epoch=progression,bounds=read(OUT/'bounds.json')))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker',type=int,choices=SEEDS)
    args = p.parse_args()
    if args.worker is not None:
        worker(args.worker)
        return
    STAGE.mkdir(parents=True,exist_ok=True)
    with (RUN/'study.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg = identity()
        manifest(OUT,cfg)
        manifest(STAGE,cfg)
        with ThreadPoolExecutor(len(SEEDS)) as pool:
            list(pool.map(dispatch,SEEDS))
        summarize()


if __name__=='__main__':
    main()
