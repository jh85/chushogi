"""Train and grade the matched and extended 742 models at fixed optimizer work."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

import nonlinear_early_grade642 as grade
import scale742_data as data
from common import manifest, save, sha

base, match = grade.base, grade.match
RUN, OUT, read = data.RUN,data.OUT,data.read
BATCH=32
TARGET={'warm':1,'small':3648,'full':14592}
EXPORTS={'warm':(1,),'small':(912,3648),'full':(912,3648,7296,14592)}
AFFINITY=(0,1,12)


def training_config():
    prior=grade.fit.rate.OUT/'config.json'
    recipe=read(base.fit.OUT/'fit/config.json')
    native={n:sha(match.SNAP/n) for n in ('chushogi-ab','ab-tests')}
    if native!=read(prior)['native'] or sha(base.fit.OUT/'fit/config.json')!=read(prior)['training']:
        raise ValueError('Frozen inference or loss recipe changed')
    return dict(driver=sha(__file__),data=sha(OUT/'config.json'),old_recipe=sha(prior),
        modules={Path(p).name:sha(p) for p in [base.__file__,base.audit.__file__,base.fit.__file__,
            base.train.base.fit.__file__,grade.__file__,match.__file__]},native=native,
        initial_network=sha(data.pilot.NET),seeds=list(data.SEEDS),batch=BATCH,
        lr=recipe['learning_rate'],mixer_lr=.0002,cap_cp=recipe['cap_cp'],
        temperature_cp=recipe['temperature_cp'],ranking_weight=recipe['ranking_weight'],
        target=TARGET,exports={k:list(v) for k,v in EXPORTS.items()},cores=list(AFFINITY),
        torch=str(torch.__version__),numpy=np.__version__,gpu='none')


def load_rows(name):
    archive=OUT/(name+'.json.gz')
    receipt=read(OUT/name/'config.json')
    if receipt['protocol']!=sha(OUT/'config.json') or receipt['data']!=sha(archive) or receipt['teacher']!=data.TEACHER:
        raise ValueError('Wrong dataset '+name)
    rows=data.sibling.read_archive(archive)
    if len(rows)!=receipt['roots'] or len({r['id'] for r in rows})!=len(rows):
        raise ValueError('Invalid dataset size or repeated root')
    return rows


def tensors(rows,original):
    ids,y,active=base.train.base.fit.dataset(rows)
    return ids,y,active,base.fit.material_for(ids,original)


def batches(n,seed,start,stop):
    # Index the infinite stream of joined epoch permutations directly on resume.
    @lru_cache(maxsize=2)
    def order(epoch):
        return np.random.default_rng([seed,epoch]).permutation(n)
    for step in range(start,stop):
        epoch,pos=divmod((step-1)*BATCH,n)
        ix=order(epoch)[pos:pos+BATCH]
        if len(ix)<BATCH:
            ix=np.concatenate((ix,order(epoch+1)[:BATCH-len(ix)]))
        yield ix


def update(model,opt,tensors,indices,cfg):
    x,y,active,material=(t[indices] for t in tensors)
    b,r,w=base.objective(model(x,material),y,active,cfg)
    loss=b.mean()+cfg['ranking_weight']*r.sum()/w.sum().clamp(min=1)
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite optimizer loss')
    opt.zero_grad()
    loss.backward()
    opt.step()
    base.audit.rescale(model.output,cfg['cap_cp']/100)
    return loss.item()


def observe(net,rows,ids,cfg):
    cp=match.natives(net,rows)
    if not np.array_equal(cp,base.integer_scores(net,ids.numpy())[0]):
        raise ValueError('Native and independent integer scores differ')
    return grade.counts(rows,cp,cfg['temperature_cp'])


def directory(arm,seed):
    return RUN/'fit'/arm/str(seed)


def fit(arm,seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg=read(OUT/'fit/config.json')
    if cfg!=training_config():
        raise ValueError('Changed training protocol')
    protocol=sha(OUT/'fit/config.json')
    rows=load_rows(arm)
    original=base.train.base.read_net(data.pilot.NET,16)
    packed=tensors(rows,original)
    receipt=read(OUT/arm/'config.json')
    if int(packed[2].sum())!=receipt['ordinary'] or not packed[2].any(-1).all():
        raise ValueError('Incorrect usable label count')
    if arm!='warm' and (receipt['ordinary']!=data.SIZES[arm] or rows[:32]!=load_rows('warm')):
        raise ValueError('Wrong training arm or shared first batch')
    panel=rows if arm=='warm' else load_rows('development')
    panel_ids=base.train.base.fit.dataset(panel)[0]
    model=base.Mixer(original,seed)
    opt=torch.optim.Adam([{'params':[model.table,model.output]},
                          {'params':[model.mixing,model.bias],'lr':cfg['mixer_lr']}],lr=cfg['lr'])
    folder=directory(arm,seed)
    folder.mkdir(parents=True,exist_ok=True)
    last=folder/'last.pt'
    identity=(protocol,sha(OUT/arm/'config.json'),arm,seed)
    step,elapsed=0,0.
    source=last if last.exists() else directory('warm',seed)/'last.pt'
    if last.exists() or arm!='warm':
        ck=torch.load(source,map_location='cpu',weights_only=True)
        expected=identity if source==last else (protocol,sha(OUT/'warm/config.json'),'warm',seed)
        if ck['identity']!=expected or (source!=last and ck['step']!=1):
            raise ValueError('Incompatible checkpoint')
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        step,elapsed=ck['step'],ck['seconds']
    stream=[np.arange(BATCH)] if arm=='warm' and step==0 else batches(len(rows),seed,step,TARGET[arm])
    for ix in stream:
        start=time.monotonic()
        loss=update(model,opt,packed,ix,cfg)
        elapsed+=time.monotonic()-start
        step+=1
        if step in EXPORTS[arm]:
            net=folder/f'step-{step}.nnue'
            base.export(model,original,net)
            groups=observe(net,panel,panel_ids,cfg)
            report=OUT/'fit'/arm/str(seed)
            report.mkdir(parents=True,exist_ok=True)
            save(report/f'step-{step}.json',dict(protocol=protocol,data=receipt['data'],seed=seed,
                 arm=arm,step=step,seconds=elapsed,network=sha(net),by_game=groups,
                 panel='training warm-up' if arm=='warm' else 'development',batch_loss=loss))
        if step%128==0 or step in EXPORTS[arm]:
            tmp=last.with_suffix('.tmp')
            torch.save(dict(identity=identity,step=step,seconds=elapsed,model=model.state_dict(),
                            optimizer=opt.state_dict()),tmp)
            tmp.replace(last)
            print(arm,seed,step,round(elapsed,2),flush=True)
    if step!=TARGET[arm]:
        raise ValueError('Incomplete training')
    for end in EXPORTS[arm]:
        result=read(OUT/'fit'/arm/str(seed)/f'step-{end}.json')
        if result['network']!=sha(folder/f'step-{end}.nnue') or result['protocol']!=protocol:
            raise ValueError('Wrong export')


def run_arm(arm):
    manifest(OUT/'fit',training_config())
    def dispatch(job):
        seed,core=job
        with (RUN/f'fit-{arm}-{seed}.log').open('a') as log:
            subprocess.run(['taskset','-c',str(core),sys.executable,'-u',str(Path(__file__).resolve()),
                arm,'--seed',str(seed)],cwd=data.ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(data.SEEDS)) as pool:
        list(pool.map(dispatch,zip(data.SEEDS,AFFINITY,strict=True)))
    save(OUT/'fit'/arm/'complete.json',dict(protocol=sha(OUT/'fit/config.json'),arm=arm,
         steps=TARGET[arm],seeds=list(data.SEEDS)))


def final_grade():
    cfg=training_config()
    if cfg!=read(OUT/'fit/config.json'):
        raise ValueError('Training configuration changed')
    rows={k:load_rows(k) for k in ['small','full','development','test']}
    def inputs(group):
        return {data.key(v['sfen']) for row in group for v in [row,*row['children']]}
    def games(group):
        return {r['seed'] for r in group}
    full_by_id={r['id']:r for r in rows['full']}
    if any(full_by_id.get(r['id'])!=r for r in rows['small']):
        raise ValueError('Incorrect nested dataset')
    seen,seen_games=set(),set()
    for k in ['full','development','test']:
        keys,source_games=inputs(rows[k]),games(rows[k])
        if len(keys)!=4*len(rows[k]) or keys & seen or source_games & seen_games:
            raise ValueError('Train/development/test overlap')
        seen.update(keys)
        seen_games.update(source_games)
    test=rows['test']
    ids=base.train.base.fit.dataset(test)[0]
    results={}
    for arm,step in [('small',3648),('full',3648),('full',7296),('full',14592)]:
        label=f'{arm}-{step}'
        results[label]=[]
        for seed in data.SEEDS:
            net=directory(arm,seed)/f'step-{step}.nnue'
            rec=read(OUT/'fit'/arm/str(seed)/f'step-{step}.json')
            if sha(net)!=rec['network'] or rec['protocol']!=sha(OUT/'fit/config.json'):
                raise ValueError('Changed graded export')
            results[label].append(observe(net,test,ids,cfg))
            subprocess.run([str(match.SNAP/'ab-tests'),str(net)],cwd=match.SNAP,check=True)
    save(OUT/'test-counts.json',results)
    contrasts={}
    for name,a,b in [('corpus','full-3648','small-3648'),('duration','full-14592','full-3648')]:
        contrasts[name]=grade.estimates(dict(selected=results[a],control=results[b]),
                                        dict(bootstrap_seed=1940742,resamples=20000))
    save(OUT/'grading.json',dict(protocol=sha(OUT/'fit/config.json'),counts=sha(OUT/'test-counts.json'),
         contrasts=contrasts,test_games=len(games(test)),test_roots=len(test),overlap=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm',choices=[*TARGET,'grade'])
    parser.add_argument('--seed',type=int,choices=data.SEEDS)
    args=parser.parse_args()
    if args.seed is not None:
        fit(args.arm,args.seed)
    else:
        with (RUN/'fit.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if args.arm=='grade':
                final_grade()
            else:
                run_arm(args.arm)
