"""Matched width-16 export-precision experiment on the promoted search-label corpus."""
from itertools import combinations
from pathlib import Path
import fcntl
import os
import statistics
import struct
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

import supervision_transfer_fit642 as historical
import lion_royal642 as trial
import capped_readout as fine
from common import manifest, revision, save, sha

exp, base = historical.exp, trial.screen.base
ROOT = exp.prev.ROOT
OUT = ROOT/'research/results/readout-precision642'
RUN = ROOT/'research/runs/readout-precision642'
DESIGN = Path(__file__).with_name('readout-precision642.md')
BOOT = 1634200


def prepare():
    historical.verify_inputs()
    meta = exp.prev.load(historical.MODELS/'config.json')
    original = base.read_net(trial.task.pilot.NET, 16)
    if sha(trial.task.pilot.NET)!=meta['initialization']:
        raise ValueError('initial material prior changed')
    broad = exp.study.read_archive(exp.BROAD)
    old = [r for r in broad+exp.study.read_archive(exp.EARLIER) if r['split']=='train']
    new = exp.study.read_archive(exp.DEEP)
    validation = [r for r in broad if r['split']=='validation']
    if {r['seed'] for r in old+new} & {r['seed'] for r in validation}:
        raise ValueError('training trajectory in validation')
    def keys(rows):
        return {exp.sibling.input_key(c['sfen']) for r in rows for c in [r,*r['children']]}
    if keys(old+new) & keys(validation):
        raise ValueError('training position in validation')
    signed, y, mask, _ = trial.prepare(old)
    with np.load(exp.TENSORS,allow_pickle=False) as archived:
        if archived['root_ids'].tolist()!=[r['id'] for r in new]:
            raise ValueError('changed training tensor order')
        extra, target, active = [torch.from_numpy(archived[k]) for k in ('ids','targets','mask')]
    length = max(signed['control'].shape[-1],extra.shape[-1])
    ids = torch.cat([F.pad(t,(0,length-t.shape[-1])) for t in (signed['control'],extra)])
    data = (ids,torch.cat([y,target]),torch.cat([mask,active]))
    if (len(old),len(new),len(validation),int(data[2].sum()))!=(1766,48,410,4681):
        raise ValueError('unexpected training or validation population')
    fixed = torch.tensor(np.r_[0,original[:-1,0]].astype(np.float32)/256)
    material = (fixed[ids.abs()]*ids.sign()).sum(-1).clamp(-128,128)
    material *= -float(original[-1,0])*100/128
    validation_ids,_,_ = trial.fit.dataset(validation)
    return meta,original,data,material,validation,validation_ids.numpy()


def cpp_scores(path,rows):
    commands = ['setoption name EvalFile value '+str(path)]
    for r in rows:
        for c in r['children']:
            commands.extend(['position sfen '+c['sfen'],'eval'])
    lines = subprocess.check_output(['./chushogi-ab'],input='\n'.join(commands+['quit','']),text=True).splitlines()
    if len(lines)!=3*len(rows) or any(not line.startswith('eval ') for line in lines):
        raise ValueError('native player failed to load or evaluate '+str(path))
    return -np.array([int(line.split()[1]) for line in lines]).reshape(-1,3)


def inspect_head(path,rows,ids,fitted_head,scale,temperature):
    raw = path.read_bytes()
    if scale==128:
        if raw[:8]!=b'CHUNN001':
            raise ValueError('unexpected legacy encoding')
        offset=8
    else:
        if raw[:8]!=b'CHUNN005' or struct.unpack_from('<5H',raw,8)!=(1,16,trial.BASE,256,scale):
            raise ValueError('fine header did not round-trip')
        offset=18
    table = np.frombuffer(raw,offset=offset,dtype='<i2').reshape(trial.BASE+1,16).astype(np.int64)
    head = table[-1]
    padded = np.vstack([np.zeros(16,dtype=np.int64),table[:-1]])
    native = cpp_scores(path,rows)
    residual_errors = []
    for start in range(0,len(ids),16):
        x = ids[start:start+16]
        acc = (padded[np.abs(x)]*np.sign(x)[...,None]).sum(-2)
        acc[...,0] = acc[...,0].clip(-32768,32768)
        acc[...,1:] = acc[...,1:].clip(-256,256)
        total = acc @ head
        mover_cp = -np.sign(total)*((100*np.abs(total))//(256*scale)).clip(0,24000)
        if not np.array_equal(mover_cp,native[start:start+len(x)]):
            raise ValueError('Python/C++ export mismatch')
        error = acc[...,1:] @ (head[1:]/scale-fitted_head) * (100/256)
        residual_errors.extend(np.abs(error))
    games = sorted({r['seed'] for r in rows})
    counts = {seed:np.zeros(5) for seed in games}
    for r,scores,errors in zip(rows,native,residual_errors,strict=True):
        sums = counts[r['seed']]
        ordinary = [(c,cp,e) for c,cp,e in zip(r['children'],scores,errors) if trial.fit.ordinary(c)]
        for c,cp,e in ordinary:
            points = c['labels']['256']['points']
            sums[2:] += [abs(1/(1+np.exp(-cp/temperature))-points),e,1]
        for (c,cp,_),(d,dp,_) in combinations(ordinary,2):
            low,high = [c['labels'][k]['points']-d['labels'][k]['points'] for k in ('64','256')]
            if abs(low)>=.01 and high!=0:
                sums[:2] += [(1+np.sign(high*(cp-dp)))/2,1]
    observations = np.stack(list(counts.values()))
    credit,pairs,error,head_error,n = observations.sum(axis=0)
    if (pairs,n)!=(463,1069):
        raise ValueError('wrong diagnostic population')
    metrics = dict(ordering=credit/pairs,teacher_mae=error/n,head_mae_cp=head_error/n,
                   cap_cp=float(np.abs(head[1:]).sum()*100/scale),nonzero=int(np.count_nonzero(head[1:])),
                   sha256=sha(path),native_parity_children=int(native.size))
    return metrics, observations


def identical_search(legacy,rescaled):
    roots = exp.prev.load(ROOT/'research/results/sibling-pilot642/width-cost.json')['roots'][::3]
    times = {'legacy':[], 'rescaled':[]}
    reference = None
    for name in ('legacy','rescaled','rescaled','legacy','rescaled','legacy','legacy','rescaled'):
        path = legacy if name=='legacy' else rescaled
        cmd = ['./ab-lab','bench','2','2','0',path,'1','0']
        lines = subprocess.check_output(cmd,input='\n'.join(roots)+'\n',text=True).splitlines()
        fields = [line.split('\t') for line in lines]
        if len(fields)!=len(roots) or any(len(r)!=7 for r in fields):
            raise ValueError('incomplete native benchmark')
        signature = [r[:5]+[r[6]] for r in fields]
        if reference is None:
            reference = signature
        if signature!=reference:
            raise ValueError('rescaling changed a search tree')
        times[name].append(sum(int(r[5]) for r in fields))
    return dict(roots=len(roots),total_nodes=sum(int(r[2]) for r in reference),times_us=times,
                throughput_ratio=statistics.median(times['legacy'])/statistics.median(times['rescaled']))


def contrasts(observations):
    old,new = (np.mean(observations[k],axis=0) for k in (128,fine.OUTPUT_SCALE))
    if not np.array_equal(old[:,[1,4]],new[:,[1,4]]):
        raise ValueError('unpaired validation observations')
    rng = np.random.default_rng(BOOT)
    draws = rng.integers(len(old),size=(10000,len(old)))
    result = {}
    for name,col,den in [('head_mae_cp',3,4),('teacher_mae',2,4),('ordering',0,1)]:
        change = new[:,col]-old[:,col]
        samples = change[draws].sum(axis=1)/old[:,den][draws].sum(axis=1)
        result[name] = dict(legacy=old[:,col].sum()/old[:,den].sum(),fine=new[:,col].sum()/new[:,den].sum(),
            delta=change.sum()/old[:,den].sum(),paired_game95=np.quantile(samples,[.025,.975]).tolist())
    return result


def run():
    os.chdir(ROOT)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta,initial,data,material,validation,ids = prepare()
    seeds = exp.FIT_SEEDS
    promoted = exp.prev.load(ROOT/'research/results/supervision-rematch642/match-summary.json')['candidate']
    controls = {str(s):sha(historical.model('search',s)) for s in seeds}
    if controls[str(seeds[0])]!=promoted:
        raise ValueError('first seed is not the confirmed playing export')
    for src in (base,trial,trial.fit,trial.screen):
        if sha(src.__file__)!=meta['trainer'][Path(src.__file__).name]:
            raise ValueError('historical trainer changed')
    binaries = ['chushogi-ab','ab-lab','ab-tests']
    files = ['src/ab/state.cpp','src/ab/state.h','tests/ab_export_test.py','tests/ab_test.cpp',*binaries]
    manifest(OUT,dict(design=sha(DESIGN),driver=sha(__file__),exporter=sha(fine.__file__),revision=revision(),
        files={f:sha(ROOT/f) for f in files},training_config=sha(historical.MODELS/'config.json'),
        training_inputs=exp.prev.load(exp.OUT/'config.json')['training_files'],legacy_sha256=controls,
        temperature_cp=meta['temperature_cp'],seeds=seeds,bootstrap_seed=BOOT,validation_games=len({r['seed'] for r in validation}),
        training_roots=len(data[0]),ordinary_training_children=int(data[2].sum()),validation_roots=len(validation),
        cap_cp=fine.RESIDUAL_BUDGET*100/fine.OUTPUT_SCALE,scales=[128,fine.OUTPUT_SCALE],
        cpu=sorted(os.sched_getaffinity(0)),torch=str(torch.__version__),numpy=np.__version__))
    if (OUT/'summary.json').is_file():
        previous = exp.prev.load(OUT/'summary.json')
        if previous['config']!=sha(OUT/'config.json') or previous['integer_rescale']['sha256']!=sha(OUT/'exact-rescale.nnue'):
            raise ValueError('completed experiment does not match the frozen manifest')
        for seed in seeds:
            entry = previous['models'][str(seed)]
            for scale,path in ((128,OUT/(base.model_id(16,2,seed)+'.nnue')),(fine.OUTPUT_SCALE,OUT/f'fine-{seed}.nnue')):
                if sha(path)!=entry[str(scale)]['sha256']:
                    raise ValueError('completed export changed: '+str(path))
        print('Verified completed width-16 experiment and its seven exports.',flush=True)
        return
    # The frozen trainer writes epoch checkpoints and exports into its module's run directories.
    # Bind those destinations to this experiment before invoking it, in this single-process driver.
    base.RUN,base.OUT = RUN,OUT
    example = fine.residual_weights(np.full(1023,(364/128)/1023))
    if np.count_nonzero(example)!=1023 or np.abs(example.astype(int)).sum()>fine.RESIDUAL_BUDGET:
        raise ValueError('wide residual cannot use all 1,023 outputs at the fixed cap')
    observations = {128:[],fine.OUTPUT_SCALE:[]}
    models = {}
    for seed in seeds:
        name = base.model_id(16,2,seed)
        fit_stats = base.train(data,material,initial,16,2,seed,meta['temperature_cp'])
        ck = torch.load(RUN/(name+'.pt'),map_location='cpu',weights_only=True)
        legacy = OUT/(name+'.nnue')
        if ck['epoch']!=meta['epochs'] or sha(legacy)!=controls[str(seed)]:
            raise ValueError(f'width-16 control did not reproduce for seed {seed}')
        table = base.read_net(legacy,16)
        head = ck['head'].numpy().astype(np.float64)
        path = OUT/f'fine-{seed}.nnue'
        fine.export(path,table[:-1],table[-1,0],head)
        if path.read_bytes()[18:-32]!=legacy.read_bytes()[8:-32]:
            raise ValueError('feature table changed in fine export')
        entry = dict(fit_seconds=fit_stats['seconds'],float_head=head.tolist())
        for net,scale in [(legacy,128),(path,fine.OUTPUT_SCALE)]:
            report,obs = inspect_head(net,validation,ids,head,scale,meta['temperature_cp'])
            entry[str(scale)] = report
            observations[scale].append(obs)
            subprocess.run([sys.executable,'tests/ab_export_test.py',net],check=True)
            subprocess.run(['./ab-tests',net],check=True)
        if seed==seeds[0]:
            rescaled = OUT/'exact-rescale.nnue'
            fine.export(rescaled,table[:-1],table[-1,0],table[-1,1:].astype(float)/128)
            if not np.array_equal(cpp_scores(legacy,validation),cpp_scores(rescaled,validation)):
                raise ValueError('integer rescaling changed validation scores')
            timing = identical_search(legacy,rescaled)
        models[str(seed)] = entry
        print('Verified matched exports for seed',seed,flush=True)
    result = dict(config=sha(OUT/'config.json'),models=models,metrics=contrasts(observations),
                  integer_rescale=dict(sha256=sha(OUT/'exact-rescale.nnue'),**timing),
                  synthetic_wide_nonzero=int(np.count_nonzero(example)),validation_ordinary_children=1069,
                  validation_rank_pairs=463)
    save(OUT/'summary.json',result)
    print(result['metrics'],flush=True)


if __name__=='__main__':
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
