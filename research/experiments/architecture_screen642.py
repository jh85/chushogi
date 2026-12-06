"""Game-grouped screen of signed and selectively untied piece-square NNUEs."""
from collections import defaultdict
import fcntl
from itertools import combinations
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import width_cap642 as base
from common import manifest, revision, save, sha
from train import FEATURES, FLAG, ROLES, SQUARE_BASE

fit, task = base.fit, base.task
ROOT = task.ROOT
OUT = ROOT/'research/results/architecture-screen642'
RUN = ROOT/'research/runs/architecture-screen642'
FAMILIES = {'signed': [], 'lions': ['n','+o'], 'royals': ['k','+e'],
            'lions-royals': ['n','+o','k','+e'], 'all': ROLES}
WIDTHS = (16,64)
SEEDS = base.SEEDS
FOLD_SEED = 1264200
BOOT_SEED = 1274200
BUDGET = 2 * base.BASE_BUDGET


def layout(roles):
    """Compact training rows and their expansion into the existing engine format (one-based IDs)."""
    original = np.arange(FEATURES+1)
    squares = np.array([i for i in range(SQUARE_BASE+1,FLAG+1)
                        if ROLES[(i-SQUARE_BASE-1)//144] in roles], dtype=int)
    opponent = original.copy()
    opponent[squares] = FEATURES+1+np.arange(len(squares))
    origin = np.concatenate((original,squares))
    export = original[1:]
    if roles:
        export = np.concatenate((export,opponent[SQUARE_BASE+1:FLAG+1]))
    return torch.from_numpy(opponent), origin, export


def train_export(path, data, original, origin, export, width, seed, temperature, split_layout):
    ids, targets, mask = data
    initial = np.zeros((FEATURES+1,width-1), dtype=np.float32)
    initial[1:,:15] = original[:-1,1:]/256.
    if width==64:
        initial[1:,15:] = np.random.default_rng(seed).integers(-8,9,(FEATURES,48))/256.
    # Both perspectives begin with identical piece-square weights in every arm.
    table = torch.nn.Parameter(torch.from_numpy(initial[origin]))
    head = torch.nn.Parameter(torch.zeros(width-1))
    with torch.no_grad():
        head[:15].copy_(torch.from_numpy(original[-1,1:].astype(np.float32))/128)
    fixed = np.r_[0, original[:-1,0]][origin]
    material = (torch.tensor(fixed.astype(np.float32)/256)[ids.abs()]*ids.sign()).sum(-1).clamp(-128,128)
    material *= -float(original[-1,0])*100/128
    opt = torch.optim.Adam([table,head],lr=fit.LR)
    left,right = zip(*fit.PAIRS)
    for epoch in range(fit.EPOCHS):
        order = np.random.default_rng([seed,epoch]).permutation(len(ids))
        for start in range(0,len(order),fit.BATCH):
            b = order[start:start+fit.BATCH]
            x,y,active = ids[b],targets[b],mask[b]
            if not active.any():
                continue
            acc = (table[x.abs()]*x.sign().unsqueeze(-1)).sum(-2).clamp(-1,1)
            cp = material[b]-100*(acc@head)
            value = F.binary_cross_entropy_with_logits(cp[active]/temperature,y[:,:,1][active])
            low,high = (y[:,left]-y[:,right]).unbind(-1)
            weight = (active[:,left]&active[:,right])*(low.abs()/.01).clamp(max=1)
            weight = weight*torch.where(low*high>0,1.,.25)*(high!=0)
            rank = F.softplus(-high.sign()*(cp[:,left]-cp[:,right])/100)
            loss = value + fit.PAIR_WEIGHT*(rank*weight).sum()/weight.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            base.project(head,BUDGET/128)
    rounded = np.rint(256*table.detach().numpy())
    if not np.isfinite(rounded).all() or rounded.min() < -32768 or rounded.max() > 32767:
        raise ValueError('feature weight cannot be represented')
    rows = np.column_stack((fixed,rounded)).astype('<i2')
    readout = np.r_[original[-1,0],base.integer_head(head,BUDGET)].astype('<i2')
    header = base.header(width)
    if split_layout:
        header = (b'CHUNN002' if width==16 else b'CHUNN003')+struct.pack('<5H',2,width,len(export),256,128)
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(header+rows[export].tobytes()+readout.tobytes())
    tmp.replace(path)
    return rows,readout


def verify_and_score(path, validation, ids, table, head, temperature):
    sfens = [c['sfen'] for r in validation for c in r['children']]
    commands = ['setoption name EvalFile value '+str(path)]
    for sfen in sfens:
        commands.extend(['position sfen '+sfen,'eval'])
    run = subprocess.run(['./chushogi-ab'],input='\n'.join([*commands,'quit','']),text=True,
                         capture_output=True,check=True)
    lines = run.stdout.splitlines()
    if len(lines)!=len(sfens) or any(not s.startswith('eval ') for s in lines):
        raise ValueError('engine did not score every child')
    cpp = -np.array([int(s.split()[1]) for s in lines]).reshape(-1,3)
    # Independently score compact training rows before their expansion to the engine's two banks.
    for i in range(0,len(ids),32):
        x = ids[i:i+32].numpy()
        acc = (table[np.abs(x)]*np.sign(x)[...,None]).sum(axis=-2)
        acc[...,0] = acc[...,0].clip(-32768,32768)
        acc[...,1:] = acc[...,1:].clip(-256,256)
        cp = -np.trunc((acc@head)*100/32768).clip(-24000,24000)
        if not np.array_equal(cp,cpp[i:i+len(x)]):
            raise ValueError('integer reference differs from the C++ export')
    totals = defaultdict(lambda:np.zeros(4))
    for r, scores in zip(validation,cpp):
        group = totals[r['seed']]
        ordinary = [(c,cp) for c,cp in zip(r['children'],scores) if fit.ordinary(c)]
        for c,cp in ordinary:
            prediction = 1/(1+np.exp(-cp/temperature))
            group[2:] += [abs(prediction-c['labels']['256']['points']),1]
        for (a,ca),(b,cb) in combinations(ordinary,2):
            low,high = (a['labels'][k]['points']-b['labels'][k]['points'] for k in ('64','256'))
            if abs(low)>=.01 and high!=0:
                group[:2] += [(1+np.sign(high*(ca-cb)))/2,1]
    subprocess.run(['./ab-tests',path],stdout=subprocess.DEVNULL,check=True)
    return {str(k):v.tolist() for k,v in totals.items()}


def summarize(records, games):
    names = [f'{family}-{width}' for width in WIDTHS for family in FAMILIES]
    models, counts = {}, []
    for name in names:
        seeds = []
        for seed in SEEDS:
            merged = {}
            for fold in range(3):
                part = records[f'{name}-f{fold}-s{seed}']['games']
                if merged.keys() & part.keys():
                    raise ValueError('duplicate out-of-fold predictions')
                merged.update(part)
            if set(merged)!=set(map(str,games)):
                raise ValueError('missing out-of-fold predictions')
            seeds.append([merged[str(g)] for g in games])
        array = np.array(seeds)
        combined = array.mean(axis=0)
        good,pairs,error,n = combined.sum(axis=0)
        if (pairs,n)!=(1985,4322):
            raise ValueError('unexpected evaluation population')
        counts.append(combined)
        rates = array[:,:,0].sum(axis=1)/pairs
        models[name] = dict(agreement=good/pairs,mae=error/n,by_seed=rates.tolist())
    # Centered max-absolute bootstrap deviations yield simultaneous, descriptive
    # bands for the nine comparisons to signed-16, conditional on these fits.
    counts = np.asarray(counts)
    deltas = counts[1:,:,0]-counts[0,:,0]
    den = counts[0,:,1]
    estimates = deltas.sum(axis=1)/den.sum()
    rng = np.random.default_rng(BOOT_SEED)
    maxima = []
    for _ in range(100):
        draw = rng.integers(len(games),size=(100,len(games)))
        boot = deltas[:,draw].sum(axis=2)/den[draw].sum(axis=1)
        maxima.extend(np.abs(boot-estimates[:,None]).max(axis=0))
    radius = np.quantile(maxima,.95)
    for name,delta in zip(names[1:],estimates):
        models[name]['delta_vs_signed16'] = delta
        models[name]['simultaneous95'] = [delta-radius,delta+radius]
    return models


def run():
    os.chdir(ROOT)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    archive = task.OUT/'labels.json.gz'
    prior = task.pilot.load(base.OUT/'config.json')
    paths = [Path(__file__),Path(base.__file__),Path(fit.__file__),ROOT/'research/train.py',
             ROOT/'research/diagnostics/sibling_scale642.py',ROOT/'chushogi-ab',ROOT/'ab-tests',ROOT/'ab-lab',
             ROOT/'research/diagnostics/width_cap642_diagnostics.py']
    if sha(archive)!=prior['labels'] or sha(task.pilot.NET)!=prior['start']:
        raise ValueError('changed data or initialization')
    rows = [r for r in task.read_archive(archive) if r['split']=='train']
    games = sorted({r['seed'] for r in rows})
    owned = {}
    for r in rows:
        for c in [r,*r['children']]:
            key = task.input_key(c['sfen'])
            if owned.setdefault(key,r['seed'])!=r['seed']:
                raise ValueError('effective input shared between games')
    folds = {int(s):i%3 for i,s in enumerate(np.random.default_rng(FOLD_SEED).permutation(games))}
    cfg = dict(revision=revision(),files={str(p.relative_to(ROOT)):sha(p) for p in paths},
               labels=sha(archive),initial=sha(task.pilot.NET),families=FAMILIES,widths=list(WIDTHS),seeds=list(SEEDS),
               rules='lishogi',fold_seed=FOLD_SEED,game_folds={str(k):v for k,v in folds.items()},
               positions=len(rows),games=len(games),epochs=fit.EPOCHS,lr=fit.LR,batch=fit.BATCH,
               rank_weight=fit.PAIR_WEIGHT,cap_cp=BUDGET*100/128,bootstrap_seed=BOOT_SEED,bootstrap_replicates=10000,
               training_subset='only previous train split, out-of-fold by source game',torch=str(torch.__version__),
               numpy=np.__version__,cpu=sorted(os.sched_getaffinity(0)),gpu='none',
               primary='ordinary mover-side integer ordering, 64 gap >= .01, nonzero 256 gap, half ties',
               comparison='all nine contrasts with signed-16, simultaneous centered game-bootstrap bands')
    manifest(OUT,cfg)
    manifest(RUN,cfg)
    original = base.read_net(task.pilot.NET,16)
    data = fit.dataset(rows)
    records = {}
    for fold in range(3):
        testing = torch.tensor([folds[r['seed']]==fold for r in rows])
        train_rows = [r for r in rows if folds[r['seed']]!=fold]
        test_rows = [r for r in rows if folds[r['seed']]==fold]
        temperature = fit.calibrate(train_rows)
        for family,roles in FAMILIES.items():
            opponent,origin,export = layout(roles)
            ids = torch.where(data[0]<0,-opponent[data[0].abs()],data[0])
            train = (ids[~testing],data[1][~testing],data[2][~testing])
            for width in WIDTHS:
                for seed in SEEDS:
                    name = f'{family}-{width}-f{fold}-s{seed}'
                    path, done = RUN/(name+'.nnue'),RUN/(name+'.json')
                    if done.exists():
                        record = task.pilot.load(done)
                        if sha(path)!=record['sha256']:
                            raise ValueError(f'changed export {name}')
                    else:
                        start = time.monotonic()
                        table,head = train_export(path,train,original,origin,export,width,seed,temperature,bool(roles))
                        fit_seconds = time.monotonic()-start
                        results = verify_and_score(path,test_rows,ids[testing],table,head,temperature)
                        record = dict(games=results,sha256=sha(path),seconds=fit_seconds,temperature_cp=temperature)
                        save(done,record)
                    records[name] = record
            print(f'Completed fold {fold+1}/3, {family}',flush=True)
    models = summarize(records,games)
    from width_cap642_diagnostics import benchmark
    first = {k:RUN/f'{k}-f0-s{SEEDS[0]}.nnue' for k in models}
    result = dict(config=sha(OUT/'config.json'),models=models,search=benchmark(list(first),first),
                  fits=len(records),pairs=1985,children=4322,fit_seconds=sum(r['seconds'] for r in records.values()),
                  hashes={k:r['sha256'] for k,r in records.items()})
    save(OUT/'summary.json', result)
    print('Finished',len(records),'verified exports',flush=True)


if __name__=='__main__':
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'screen.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
