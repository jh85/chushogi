"""Test one signed lion-to-nearest-enemy-royal distance feature at width 16."""
from collections import Counter
import fcntl
from itertools import combinations
import os
from pathlib import Path
import re
import shutil
import statistics
import struct
import subprocess
import tempfile
import time

import numpy as np
import torch

import architecture_screen642 as screen
from common import manifest, revision, save, sha

ROOT, fit, task = screen.ROOT, screen.fit, screen.task
RUN = ROOT/'research/runs/lion-royal642'
OUT = ROOT/'research/results/lion-royal642'
BUILD = RUN/'build'
BASE = screen.FEATURES
DISTANCES = 11
HEADER = b'CHUNN004' + struct.pack('<5H',3,16,BASE+DISTANCES,256,128)
SEED_BOOT = 1284200
CXXFLAGS = '-O2 -std=c++17 -Wall -Wextra'


def distances(sfen):
    """Signed Chebyshev distances, one per lion with at least one opposing royal."""
    board, turn, _, _ = sfen.split()
    lions, royals = [[],[]], [[],[]]
    for y, rank in enumerate(board.split('/')):
        x = 0
        for token in re.findall(r'\d+|\+?[a-zA-Z]',rank):
            if token.isdigit():
                x += int(token)
                continue
            owner = int(token[-1].islower())
            if token.lower() in ('n','+o'):
                lions[owner].append((x,y))
            elif token.lower() in ('k','+e'):
                royals[owner].append((x,y))
            x += 1
    result = []
    for owner, pieces in enumerate(lions):
        targets = royals[1-owner]
        if targets:
            sign = 1 if owner==int(turn=='w') else -1
            for x,y in pieces:
                result.append(sign*min(max(abs(x-a),abs(y-b)) for a,b in targets))
    return result


def prepare(rows):
    signed, target, mask = fit.dataset(rows)
    rel = [[distances(c['sfen']) for c in r['children']] for r in rows]
    extra = torch.zeros((len(rows),3,max(len(v) for g in rel for v in g)),dtype=torch.long)
    for i,g in enumerate(rel):
        for j,v in enumerate(g):
            extra[i,j,:len(v)] = torch.tensor([d+(BASE if d>0 else -BASE) for d in v],dtype=torch.long)
    # Identical reduction length and masking in both arms.
    ids = {'control':torch.cat((signed,torch.zeros_like(extra)),dim=-1),
           'distance':torch.cat((signed,extra),dim=-1)}
    return ids,target,mask,rel


def coverage(rows,rel):
    def signature(ds):
        return tuple(ds.count(i)-ds.count(-i) for i in range(1,DISTANCES+1))
    hist = Counter()
    active = effective = ordinary = close = differing = eligible = 0
    for r, ds in zip(rows,rel):
        keep = [i for i,c in enumerate(r['children']) if fit.ordinary(c)]
        for i in keep:
            ordinary += 1
            active += bool(ds[i])
            effective += any(signature(ds[i]))
            close += any(abs(d)<=2 for d in ds[i])
            hist.update(abs(d) for d in ds[i])
        for a,b in combinations(keep,2):
            left,right = r['children'][a]['labels'],r['children'][b]['labels']
            if abs(left['64']['points']-right['64']['points'])>=.01 and left['256']['points']!=right['256']['points']:
                eligible += 1
                differing += signature(ds[a])!=signature(ds[b])
    return dict(ordinary=ordinary,with_relation=active,nonzero_signed_vector=effective,within_two=close,
                occurrences_by_distance={str(i):hist[i] for i in range(1,DISTANCES+1)},
                eligible_pairs=eligible,pairs_with_different_vectors=differing)


def build():
    (BUILD/'research').mkdir(parents=True,exist_ok=True)
    for name in ['Makefile','src','tests','research/lab.cpp']:
        link = BUILD/name
        if not link.exists():
            link.symlink_to(ROOT/name)
    subprocess.run(['make','-s','-j3','CXX=g++','CXXFLAGS='+CXXFLAGS,'chushogi-ab','ab-tests','ab-lab'],
                   cwd=BUILD,check=True)


def train_model(path, training, original, arm, seed, temp):
    origin = np.arange(BASE+1)
    if arm=='distance':
        # Independent trainable rows, all initialized to the zero padding row.
        origin = np.r_[origin,np.zeros(DISTANCES,dtype=int)]
    export = np.arange(1,len(origin))
    with tempfile.TemporaryDirectory(dir=path.parent) as tempdir:
        scratch = Path(tempdir)/'weights'
        table,head = screen.train_export(scratch,training,original,origin,export,16,seed,temp,False)
        # The historical trainer produces the signed payload. Give extra rows their own version.
        blob = scratch.read_bytes()
        if arm=='distance':
            assert np.all(table[-DISTANCES:,0]==0)
            scratch.write_bytes(HEADER+blob[8:])
        scratch.replace(path)
    return table, head


def compare(records, games, expected):
    totals, result = {}, {}
    for arm, seed_data in records.items():
        observations = []
        for seed in screen.SEEDS:
            data = seed_data[seed]
            if set(data)!=set(map(str,games)):
                raise ValueError('missing or repeated source game')
            observations.append([data[str(g)] for g in games])
        a = np.asarray(observations)
        totals[arm] = a.mean(axis=0)
        credit,pairs,error,n = a.sum(axis=1).T
        if not (np.all(pairs==expected['eligible_pairs']) and np.all(n==expected['ordinary'])):
            raise ValueError('inconsistent evaluation population')
        result[arm] = dict(agreement=float(np.mean(credit/pairs)),mae=float(np.mean(error/n)),
                           agreement_by_seed=(credit/pairs).tolist(),mae_by_seed=(error/n).tolist())
    ref,change = totals['control'],totals['distance']-totals['control']
    if np.any(change[:,[1,3]]):
        raise ValueError('unpaired observations')
    rng = np.random.default_rng(SEED_BOOT)
    for k,c in [('agreement',0),('mae',2)]:
        rates = []
        for _ in range(100):
            draw = rng.integers(len(games),size=(100,len(games)))
            rates.extend(change[:,c][draw].sum(axis=1)/ref[:,c+1][draw].sum(axis=1))
        result[k+'_difference'] = dict(estimate=result['distance'][k]-result['control'][k],
                                        game_bootstrap95=np.quantile(rates,[.025,.975]).tolist())
    return result


def timing(paths):
    roots = task.pilot.load(ROOT/'research/results/sibling-pilot642/width-cost.json')['roots']
    fixture = (ROOT/'tests/perft_cases.tsv').read_text()
    # Zero additional rows contribute nothing but still exercise all distance updates.
    control = paths['control'].read_bytes()
    zero = RUN/'zero-distance.nnue'
    zero.write_bytes(HEADER+control[8:-32]+bytes(DISTANCES*32)+control[-32:])
    paths = dict(paths,zero=zero)
    order = ['control','zero','distance','distance','zero','control',
             'distance','control','zero','zero','control','distance']
    samples = {k:[] for k in paths}
    signatures = {}
    for name in order:
        path = paths[name]
        run = subprocess.run(['./ab-lab','bench','3','2','0',path],input='\n'.join(roots)+'\n',
                             text=True,capture_output=True,check=True)
        lines = [r.split('\t') for r in run.stdout.splitlines()]
        sig = [r[:5]+r[6:] for r in lines]
        if len(lines)!=36 or any(len(r)!=7 for r in lines) or signatures.setdefault(name,sig)!=sig:
            raise ValueError('incomplete or nondeterministic fixed-depth search')
        micro = subprocess.run(['./ab-lab','evalbench',path],input=fixture,text=True,capture_output=True,check=True)
        edges,increment,refresh = map(int,re.findall(r'\d+',micro.stdout))
        samples[name].append(dict(nodes=sum(int(r[2]) for r in lines),us=sum(int(r[5]) for r in lines),
                                  edges=edges,make_eval_undo_ns=increment,refresh_ns=refresh))
    if signatures['control']!=signatures['zero']:
        raise ValueError('zero-feature control changed the tree or score')
    medians = {name:{k:statistics.median(r[k] for r in runs) for k in runs[0]} for name,runs in samples.items()}
    return dict(order=order,samples=samples,medians=medians,zero_model=sha(zero),depth=3,qdepth=2,pvs=False,
                roots=roots,feature_nps_ratio=medians['control']['us']/medians['zero']['us'])


def run():
    os.chdir(ROOT)
    build()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    prior = task.pilot.load(screen.OUT/'config.json')
    archive = task.OUT/'labels.json.gz'
    if sha(archive)!=prior['labels'] or sha(task.pilot.NET)!=prior['initial']:
        raise ValueError('training data or initialization differs from previous screen')
    rows = task.read_archive(archive)
    train,val = [[r for r in rows if r['split']==s] for s in ('train','validation')]
    folds = prior['game_folds']
    if set(folds)!={str(r['seed']) for r in train} or set(folds)&{str(r['seed']) for r in val}:
        raise ValueError('unexpected game split')
    owned = {}
    for r in rows:
        for c in [r,*r['children']]:
            key = task.input_key(c['sfen'])
            if owned.setdefault(key,r['seed'])!=r['seed']:
                raise ValueError('effective input overlap across games')
    files = [Path(__file__),Path(screen.__file__),Path(screen.base.__file__),Path(fit.__file__),
             ROOT/'Makefile',ROOT/'research/train.py',ROOT/'research/lab.cpp',ROOT/'tests/ab_test.cpp',
             ROOT/'tests/perft_cases.tsv',ROOT/'research/results/sibling-pilot642/width-cost.json',
             ROOT/'research/diagnostics/sibling_scale642.py',*sorted((ROOT/'src/ab').glob('*.[ch]*'))]
    config = dict(revision=revision(),screen_config=sha(screen.OUT/'config.json'),archive=sha(archive),
                  prior=sha(task.pilot.NET),width=16,epochs=fit.EPOCHS,lr=fit.LR,rank_weight=fit.PAIR_WEIGHT,
                  batch=fit.BATCH,cap_cp=screen.BUDGET*100/128,seeds=list(screen.SEEDS),rules='lishogi',
                  folds=folds,bootstrap_seed=SEED_BOOT,bootstrap_samples=10000,
                  primary='signed Chebyshev distance 1..11 per lion to nearest opposing royal, OOF teacher ordering',
                  secondary='ordinary-child MAE and original validation split; no weight or seed selection',
                  representative_seed=screen.SEEDS[0], torch=str(torch.__version__),numpy=np.__version__,
                  cpu=sorted(os.sched_getaffinity(0)),gpu='none',compiler=subprocess.check_output(
                      ['g++','--version'],text=True).splitlines()[0],cxxflags=CXXFLAGS,
                  files={str(p.relative_to(ROOT)):sha(p) for p in files},
                  binaries={name:sha(BUILD/name) for name in ('chushogi-ab','ab-tests','ab-lab')})
    manifest(OUT,config)
    manifest(RUN,config)
    if (OUT/'summary.json').exists():
        done = task.pilot.load(OUT/'summary.json')
        for name,digest in done['hashes'].items():
            if sha(RUN/(name+'.nnue'))!=digest:
                raise ValueError(f'changed fitted model {name}')
        for arm,digest in done['full_models'].items():
            if sha(OUT/(arm+'.nnue'))!=digest:
                raise ValueError('changed full model')
        return
    original = screen.base.read_net(task.pilot.NET,16)
    train_ids,ty,tm,td = prepare(train)
    valid_ids,_,_,vd = prepare(val)
    cov = {'cross_validation':coverage(train,td),'validation':coverage(val,vd)}
    report = dict(coverage=cov,hashes={},fit_seconds={},config=sha(OUT/'config.json'))
    os.chdir(BUILD)  # Reuse the existing verifier with the isolated experimental binaries.
    for section, test_data in [('cross_validation',train),('validation',val)]:
        merged = {arm:{s:{} for s in screen.SEEDS} for arm in train_ids}
        for fold in (range(3) if section=='cross_validation' else ['full']):
            full = fold=='full'
            tr = torch.tensor([full or folds[str(r['seed'])]!=fold for r in train])
            test_idx = torch.arange(len(val)) if full else torch.where(~tr)[0]
            test_rows = [test_data[i] for i in test_idx.tolist()]
            temperature = fit.calibrate([r for r,include in zip(train,tr.tolist()) if include])
            for seed in screen.SEEDS:
                for arm,ids in train_ids.items():
                    name = f'{arm}-{fold}-{seed}'
                    path,receipt = RUN/(name+'.nnue'),RUN/(name+'.json')
                    if not receipt.exists():
                        start = time.monotonic()
                        table,head = train_model(path,(ids[tr],ty[tr],tm[tr]),original,arm,seed,temperature)
                        seconds = time.monotonic()-start
                        eval_ids = valid_ids[arm] if full else ids
                        observations = screen.verify_and_score(path,test_rows,eval_ids[test_idx],table,head,temperature)
                        save(receipt,dict(games=observations,sha256=sha(path),fit_seconds=seconds))
                    result = task.pilot.load(receipt)
                    if sha(path)!=result['sha256'] or merged[arm][seed].keys() & result['games'].keys():
                        raise ValueError('changed model or duplicate held-out game')
                    merged[arm][seed].update(result['games'])
                    report['hashes'][name] = result['sha256']
                    report['fit_seconds'][name] = result['fit_seconds']
            print('Verified',section,fold,flush=True)
        report[section] = compare(merged,sorted({r['seed'] for r in test_data}),cov[section])
    paths = {a:OUT/(a+'.nnue') for a in train_ids}
    for arm,path in paths.items():
        shutil.copyfile(RUN/f'{arm}-full-{screen.SEEDS[0]}.nnue',path)
    report['full_models'] = {k:sha(p) for k,p in paths.items()}
    report['benchmark'] = timing(paths)
    save(OUT/'summary.json',report)
    print('Completed paired screen and matched-tree benchmark.',flush=True)


if __name__=='__main__':
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'experiment.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
