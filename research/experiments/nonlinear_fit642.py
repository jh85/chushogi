"""Train and export the matched eight-unit NNUE readout experiment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import channel_use642 as audit
from common import manifest, save, sha

fit, train, ROOT, read = audit.fit, audit.train, audit.ROOT, audit.read
NAME = 'nonlinear-head642'
RUN, OUT = ROOT/'research/runs'/NAME, ROOT/'research/results'/NAME
WIDTH, HIDDEN, EPOCH = 1024, 8, 32
SEEDS = audit.SEEDS
ROWS = train.base.fit.FEATURES
HEADER = b'CHUNN006' + struct.pack('<7H',1,WIDTH,ROWS,256,2048,HIDDEN,1024)


class Mixer(torch.nn.Module):
    def __init__(self, original, seed):
        super().__init__()
        rng = np.random.default_rng(seed)
        table = np.zeros((ROWS+1,WIDTH-1), dtype=np.float32)
        table[1:,:15] = original[:-1,1:]/256.
        table[1:,15:] = rng.integers(-8,9,size=(ROWS,WIDTH-16))/256.
        self.table = torch.nn.Parameter(torch.from_numpy(table))
        mixing = rng.uniform(-1,1,size=(HIDDEN,WIDTH-1)).astype(np.float32)/np.sqrt(np.float32(WIDTH-1))
        output = np.zeros(HIDDEN,dtype=np.float32)
        head = original[-1,1:].astype(np.float32)/128
        mass = np.abs(head).sum()
        if mass:
            mixing[0] = 0
            mixing[0,:15] = head/(2*mass)
            output[0] = mass
        self.mixing = torch.nn.Parameter(torch.from_numpy(mixing))
        self.bias = torch.nn.Parameter(torch.full((HIDDEN,),.5))
        self.output = torch.nn.Parameter(torch.from_numpy(output))

    def forward(self, ids, material):
        hidden = (self.table[ids.abs()]*ids.sign().unsqueeze(-1)).sum(-2).clamp(-1,1)
        gates = F.linear(hidden,self.mixing,self.bias).clamp(0,1)*2-1
        return material-100*(gates@self.output)


def loss_terms(cp, y, active):
    left,right = zip(*train.base.fit.PAIRS)
    bce = F.binary_cross_entropy_with_logits(cp[active],y[:,:,1][active],reduction='none')
    low,high = (y[:,left]-y[:,right]).unbind(-1)
    weight = (active[:,left]&active[:,right])*(low.abs()/.01).clamp(max=1)*torch.where(low*high>0,1.,.25)*(high!=0)
    return bce,high,weight


def objective(cp, y, active, cfg):
    bce,high,weight = loss_terms(cp/cfg['temperature_cp'],y,active)
    left,right = zip(*train.base.fit.PAIRS)
    ranking = F.softplus(-high.sign()*(cp[:,left]-cp[:,right])/100)
    return bce,ranking*weight,weight


def quantized(a,scale):
    x=np.rint(a.detach().numpy()*scale)
    if not np.isfinite(x).all() or x.min() < -32768 or x.max() > 32767:
        raise ValueError('Out-of-range int16 export')
    return x.astype('<i2')


def export(model,original,path):
    table=np.column_stack((original[:-1,0],quantized(model.table[1:],256))).astype('<i2')
    material=np.array([int(original[-1,0])*16],dtype='<i2')
    mix,bias=quantized(model.mixing,1024),quantized(model.bias,256)
    output=train.fine.residual_weights(model.output.detach().numpy())
    tmp=path.with_suffix('.tmp')
    tmp.write_bytes(HEADER+b''.join(x.tobytes() for x in (table,material,mix,bias,output)))
    tmp.replace(path)


def integer_scores(path,ids):
    raw=path.read_bytes()
    if not raw.startswith(HEADER):
        raise ValueError('Bad nonlinear export')
    data=np.frombuffer(raw,dtype='<i2',offset=len(HEADER))
    flat,material,mix,bias,output=np.split(data,np.cumsum([ROWS*WIDTH,1,HIDDEN*(WIDTH-1),HIDDEN]))
    if len(output)!=HIDDEN or np.abs(output.astype(int)).sum()>train.fine.RESIDUAL_BUDGET:
        raise ValueError('Invalid output weights')
    table=np.zeros((ROWS+1,WIDTH),dtype=np.int32)
    table[1:]=flat.reshape(ROWS,WIDTH)
    mix=mix.astype(np.int64).reshape(HIDDEN,WIDTH-1)
    cp,gates=[],[]
    for batch in np.array_split(ids.reshape(-1,ids.shape[-1]),(ids.shape[0]*ids.shape[1]+15)//16):
        acc=(table[np.abs(batch)]*np.sign(batch)[:,:,None]).sum(1)
        pre=acc[:,1:].clip(-256,256)@mix.T + bias.astype(np.int64)*1024
        gate=2*(pre.clip(0,256*1024)//1024)-256
        total=acc[:,0].clip(-32768,32768)*material.item()+gate@output
        cp.append(-np.sign(total)*np.minimum(24000,np.abs(total)*100//(256*2048)))
        gates.append(gate)
    return np.concatenate(cp).reshape(ids.shape[:2]),np.concatenate(gates).reshape(*ids.shape[:2],HIDDEN)


def worker(seed):
    study,cfg,original,data,material,val,vmat,rows=fit.prepare()
    if study!=read(fit.OUT/'fit/config.json') or protocol()!=read(OUT/'config.json'):
        raise ValueError('Source protocol changed')
    tag=train.name(WIDTH,seed)
    ckpath=RUN/(tag+'.pt')
    model=Mixer(original,seed)
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'])
    protocol_sha=sha(OUT/'config.json')
    initial,seconds=0,0.
    if ckpath.exists():
        ck=torch.load(ckpath,weights_only=True,map_location='cpu')
        if (ck['protocol'],ck['seed'])!=(protocol_sha,seed):
            raise ValueError('Wrong checkpoint')
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        initial,seconds=ck['epoch'],ck['seconds']
    else:
        x=data[0][:16]
        with torch.no_grad():
            hidden=(model.table[x.abs()]*x.sign().unsqueeze(-1)).sum(-2).clamp(-1,1)
            expected=material[:16]-100*(hidden[:,:,:15]@torch.from_numpy(original[-1,1:].astype('f')/128))
            if not torch.allclose(expected,model(x,material[:16]),atol=1e-3):
                raise ValueError('Initial model differs from linear control')
    for epoch in range(initial,EPOCH):
        start=time.monotonic()
        order=np.random.default_rng([seed,epoch]).permutation(len(material))
        for i in range(0,len(order),cfg['batch_roots']):
            ix=order[i:i+cfg['batch_roots']]
            ids,y,active=(t[ix] for t in data)
            if not active.any(): continue
            cp=model(ids,material[ix])
            bce,rank,weight=objective(cp,y,active,cfg)
            loss=bce.mean()+cfg['ranking_weight']*rank.sum()/weight.sum().clamp(min=1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            audit.rescale(model.output,cfg['cap_cp']/100)
        seconds+=time.monotonic()-start
        tmp=ckpath.with_suffix('.tmp')
        torch.save(dict(protocol=protocol_sha,seed=seed,model=model.state_dict(),optimizer=optimizer.state_dict(),
                        epoch=epoch+1,seconds=seconds),tmp)
        tmp.replace(ckpath)
        print('epoch',epoch+1,'fit seconds',round(seconds,1),flush=True)
    net=RUN/(tag+'.nnue')
    export(model,original,net)
    scores,gates=integer_scores(net,val[0].numpy())
    grouped=audit.grade.static_metrics(rows,scores,cfg['temperature_cp'])
    pooled={}
    with torch.no_grad():
        for split,d,m in [('training',data,material),('validation',val,vmat)]:
            totals=np.zeros(4)
            for i in range(0,len(m),32):
                x,y,a=(t[i:i+32] for t in d)
                if not a.any(): continue
                b,r,w=objective(model(x,m[i:i+32]),y,a,cfg)
                totals+=[b.double().sum().item(),b.numel(),r.double().sum().item(),w.double().sum().item()]
            pooled[split]=float(totals[0]/totals[1]+cfg['ranking_weight']*totals[2]/totals[3])
        fp=torch.cat([model(val[0][i:i+32],vmat[i:i+32]) for i in range(0,len(vmat),32)]).numpy()
    mask=val[2].numpy()
    save(OUT/(tag+'.json'),dict(protocol=protocol_sha,seed=seed,network=sha(net),checkpoint=sha(ckpath),
         by_game=grouped,pooled=pooled,mean_abs_export_cp=float(np.abs(fp[mask]-scores[mask]).mean()),
         unique_gate_levels=[len(np.unique(gates[mask][:,k])) for k in range(HIDDEN)],fit_seconds=seconds))


def protocol():
    controls={s:sha(audit.STAGE/(train.name(WIDTH,s)+'.nnue')) for s in SEEDS}
    for s,h in controls.items():
        if h!=read(audit.OUT/('rescaled-'+train.name(WIDTH,s)+'.json'))['network']:
            raise ValueError('Linear control mismatch')
    return dict(driver=sha(__file__),design=sha(Path(__file__).with_name(NAME+'.md')),
                training_protocol=sha(fit.OUT/'fit/config.json'),control={str(s):h for s,h in controls.items()},
                seeds=list(SEEDS),width=WIDTH,hidden=HIDDEN,epoch=EPOCH,cores=list(train.CORES),nodes=170000)


def dispatch(seed):
    with (RUN/f'{seed}.log').open('a') as log:
        subprocess.run(['taskset','-c',str(train.CORES[SEEDS.index(seed)]),sys.executable,'-u',
                        str(Path(__file__).resolve()),'--worker',str(seed)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--worker',type=int,choices=SEEDS)
    args=p.parse_args()
    if args.worker is not None:
        worker(args.worker)
    else:
        RUN.mkdir(parents=True,exist_ok=True)
        with (RUN/'fit.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            manifest(OUT,protocol())
            with ThreadPoolExecutor(len(SEEDS)) as pool:
                list(pool.map(dispatch,SEEDS))
