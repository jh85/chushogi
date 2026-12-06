"""Resumable independent-channel fits on the exact readout-precision corpus."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import readout_precision642 as control
from common import manifest, revision, save, sha

ROOT, fine, base = control.ROOT, control.fine, control.base
NAME = 'independent-width642'
OUT, RUN = ROOT/'research/results'/NAME, ROOT/'research/runs'/NAME
DESIGN = Path(__file__).with_name(NAME+'.md')
WIDTHS, SEEDS = (16,256,1024), tuple(control.exp.FIT_SEEDS)
CORES = (12,13,15)


def name(width,seed):
    return f'w{width}-s{seed}'


def tensor_hash(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def settings(meta,data,material):
    earlier = control.exp.prev.load(control.OUT/'config.json')
    controls = control.exp.prev.load(control.OUT/'summary.json')
    if controls['config']!=sha(control.OUT/'config.json') or sha(control.__file__)!=earlier['driver'] or sha(fine.__file__)!=earlier['exporter']:
        raise ValueError('reference run, data preparer or exporter changed')
    if sha(base.__file__)!=meta['trainer'][Path(base.__file__).name] or sha(control.historical.MODELS/'config.json')!=earlier['training_config']:
        raise ValueError('frozen training recipe changed')
    fit = base.fit
    if (fit.EPOCHS,fit.BATCH,fit.LR,fit.PAIR_WEIGHT)!=(meta['epochs'],meta['batch'],meta['lr'],meta['ranking_weight']):
        raise ValueError('optimizer settings differ from promoted recipe')
    sources = earlier['training_inputs']
    if any(sha(ROOT/path)!=digest for path,digest in sources.items()):
        raise ValueError('source data changed')
    return dict(protocol=sha(DESIGN),driver=sha(__file__),revision=revision(),
        reference=sha(control.OUT/'summary.json'),controls={str(s):controls['models'][str(s)]['2048']['sha256'] for s in SEEDS},
        exporter=sha(fine.__file__),prior=meta['initialization'],source_files=sources,
        loss_and_projection_reference=sha(base.__file__),data_preparer=sha(control.__file__),
        tensors={k:tensor_hash(t) for k,t in zip(('ids','targets','active','material'),(*data,material))},
        widths=list(WIDTHS),seeds=list(SEEDS),epochs=fit.EPOCHS,batch_roots=fit.BATCH,optimizer='Adam',
        learning_rate=fit.LR,ranking_weight=fit.PAIR_WEIGHT,temperature_cp=meta['temperature_cp'],
        training_roots=len(data[0]),ordinary_children=int(data[2].sum()),cap_cp=100*fine.RESIDUAL_BUDGET/fine.OUTPUT_SCALE,
        row_scale=fine.ROW_SCALE,readout_scale=fine.OUTPUT_SCALE,cores=list(CORES),threads_per_fit=1,
        torch=str(torch.__version__),numpy=np.__version__,python=sys.version.split()[0],gpu='none',
        cpu=next(line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')))


def fit_one(width,seed,cfg,original,data,material):
    tag = name(width,seed)
    local = RUN/tag
    local.mkdir(exist_ok=True)
    model,receipt = OUT/(tag+'.nnue'),OUT/(tag+'.json')
    ckpath = local/'last.pt'
    identity = dict(config=sha(OUT/'config.json'),width=width,seed=seed)
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if previous['identity']!=identity or sha(model)!=previous['sha256']:
            raise ValueError('changed completed fit '+tag)
        return
    ids,targets,mask = data
    rows = base.fit.FEATURES
    initial = np.zeros((rows+1,width-1),dtype=np.float32)
    initial[1:,:15] = original[:-1,1:] / 256.
    if width>16:
        rng = np.random.default_rng(seed)
        initial[1:,15:] = rng.integers(-8,9,size=(rows,width-16)) / 256.
    # Keep a quantized copy for auditing learning independently of the readout.
    start_columns = np.rint(256*initial[1:]).astype('<i2')
    table = torch.nn.Parameter(torch.from_numpy(initial))
    head = torch.nn.Parameter(torch.zeros(width-1))
    with torch.no_grad():
        head[:15].copy_(torch.from_numpy(original[-1,1:].astype(np.float32))/128)
    opt = torch.optim.Adam([table,head],lr=cfg['learning_rate'])
    epoch0,elapsed,cpu_seconds = 0,0.,0.
    if ckpath.exists():
        ck = torch.load(ckpath,map_location='cpu',weights_only=True)
        if ck['identity']!=identity:
            raise ValueError('incompatible checkpoint '+tag)
        with torch.no_grad():
            table.copy_(ck['table'])
            head.copy_(ck['head'])
        opt.load_state_dict(ck['optimizer'])
        epoch0,elapsed,cpu_seconds = ck['epoch'],ck['seconds'],ck['cpu_seconds']
        del ck
    left,right = zip(*base.fit.PAIRS)
    for epoch in range(epoch0,cfg['epochs']):
        wall,cpu = time.monotonic(),time.process_time()
        order = np.random.default_rng([seed,epoch]).permutation(len(ids))
        for start in range(0,len(ids),cfg['batch_roots']):
            b = order[start:start+cfg['batch_roots']]
            x,y,active = ids[b],targets[b],mask[b]
            if not active.any():
                continue
            hidden = (table[x.abs()]*x.sign().unsqueeze(-1)).sum(-2).clamp(-1,1)
            cp = material[b]-100*(hidden@head)
            value = F.binary_cross_entropy_with_logits(cp[active]/cfg['temperature_cp'],y[:,:,1][active])
            low,high = (y[:,left]-y[:,right]).unbind(-1)
            weight = (active[:,left]&active[:,right])*(low.abs()/.01).clamp(max=1)
            weight = weight*torch.where(low*high>0,1.,.25)*(high!=0)
            rank = F.softplus(-high.sign()*(cp[:,left]-cp[:,right])/100)
            loss = value+cfg['ranking_weight']*(rank*weight).sum()/weight.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            base.project(head,cfg['cap_cp']/100)
        elapsed += time.monotonic()-wall
        cpu_seconds += time.process_time()-cpu
        tmp = ckpath.with_suffix('.tmp')
        torch.save(dict(identity=identity,epoch=epoch+1,table=table.detach(),head=head.detach(),optimizer=opt.state_dict(),
                        seconds=elapsed,cpu_seconds=cpu_seconds),tmp)
        tmp.replace(ckpath)
        save(local/'progress.json',dict(**identity,epoch=epoch+1,epochs=cfg['epochs'],fit_seconds=elapsed))
    rounded = np.rint(256*table.detach().numpy()[1:])
    if not np.isfinite(rounded).all() or rounded.min() < -32768 or rounded.max() > 32767:
        raise ValueError('unrepresentable input table')
    weights = np.column_stack((original[:-1,0],rounded)).astype('<i2')
    readout = fine.export(model,weights,original[-1,0],head.detach().numpy())
    if width==16 and sha(model)!=cfg['controls'][str(seed)]:
        raise ValueError('width-16 control failed byte comparison '+tag)
    changed = (weights[:,1:]!=start_columns).any(axis=0)
    ids_active = readout[1:]!=0
    save(receipt,dict(identity=identity,sha256=sha(model),bytes=model.stat().st_size,epochs=cfg['epochs'],
        fit_seconds=elapsed,cpu_seconds=cpu_seconds,residual_nonzero=int(ids_active.sum()),
        new_columns_changed=int(changed[15:].sum()),new_columns_active=int(ids_active[15:].sum()),
        feature_columns_changed=int(changed.sum()),realized_cap_cp=float(np.abs(readout[1:].astype(int)).sum()*100/fine.OUTPUT_SCALE)))
    print('Finished',tag,'in',round(elapsed,1),'fit seconds.',flush=True)


def input_data():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta,original,data,material,_,_ = control.prepare()
    return settings(meta,data,material),original,data,material


def worker(seed,widths):
    cfg,original,data,material = input_data()
    if json.loads((OUT/'config.json').read_text())!=cfg:
        raise ValueError('worker differs from immutable run settings')
    for width in widths:
        with (RUN/(name(width,seed)+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            fit_one(width,seed,cfg,original,data,material)


def dispatch(seed,widths):
    cpu = CORES[SEEDS.index(seed)]
    cmd = ['taskset','-c',str(cpu),sys.executable,'-u',str(Path(__file__).resolve()),'--worker',str(seed),*map(str,widths)]
    with (RUN/f'seed-{seed}.log').open('a') as log:
        subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',nargs='+',type=int,help=argparse.SUPPRESS)
    parser.add_argument('--status',action='store_true')
    args = parser.parse_args()
    if args.status:
        for w in WIDTHS:
            epochs = [RUN/name(w,s)/'progress.json' for s in SEEDS]
            print(w,[json.loads(p.read_text())['epoch'] if p.exists() else 0 for p in epochs],
                  'of 16 epochs;',sum((OUT/(name(w,s)+'.json')).exists() for s in SEEDS),'verified exports')
        return
    os.chdir(ROOT)
    if args.worker:
        seed,*widths = args.worker
        if seed not in SEEDS or not widths or any(w not in WIDTHS for w in widths):
            raise ValueError('invalid fit selection')
        worker(seed,widths)
        return
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg,*_ = input_data()
        manifest(OUT,cfg)
        with ThreadPoolExecutor(len(SEEDS)) as pool:
            for widths in [(16,),(256,1024)]:
                list(pool.map(lambda s:dispatch(s,widths),SEEDS))
                print('Verified exports at widths',widths,flush=True)


if __name__=='__main__':
    main()
