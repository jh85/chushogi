"""Compare an 8-unit head with a widened 32x32 head on iteration-842 labels."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

import nonlinear_fit642 as narrow
import scale742_data as old
import scale742_fit as source
import stacked_nnue742 as wide
from common import manifest, save, sha


TEACHER = 'f362a57b7202ef11aa4410485ec06ee43ac16bc3c8b9766f93eb128472b72994'
LABELS = old.ROOT/'research/results/teacher842-pilot/labels.json.gz'
PILOT_CONFIG = old.ROOT/'research/results/teacher842-pilot/config.json'
OUT = old.ROOT/'research/results/teacher842-pilot-fit'
RUN = old.ROOT/'research/runs/teacher842-pilot-fit'
SEEDS = (8422560, 8422561, 8422562)
ENDPOINTS = (8, 32, 128, 512)
BATCH = 32
FT, FIRST, SECOND = 1024, 32, 32
BOOTSTRAPS, BOOTSTRAP_SEED = 20000, 8422563


def initialize_wide(original, seed):
    """Widen the control while keeping every added path trainable."""
    control = narrow.Mixer(original, seed)
    model = wide.StackedNNUE(original, seed, FIRST, SECOND)
    with torch.no_grad():
        model.table.copy_(control.table)
        model.mix1[:8].copy_(control.mixing)
        model.bias1[:8].copy_(control.bias)
        # Preserve the control exactly on its first eight hidden units. Keep
        # the seeded random initialization for all added first/second-layer
        # paths so their activations and derivatives are not identically zero.
        model.mix2[:8].zero_()
        model.mix2.diagonal().fill_(.5)
        model.bias2[:8].fill_(.5)
        model.output[:8].copy_(control.output)
        # A small deterministic readout wakes the new paths from step one. It
        # keeps the initial evaluation within a few centipawns of the control.
        rng = np.random.default_rng(seed + 842769)
        model.output[8:] = torch.from_numpy(
            rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=SECOND-8) * 1e-3)
    return control, model


def probe_wide_initialization(control, model, tensors, recipe):
    ids, target, active, material = (t[:8] for t in tensors)
    with torch.no_grad():
        delta = (model(ids, material) - control(ids, material)).abs()
        max_delta = float(delta.max())
        mean_delta = float(delta.mean())
    if max_delta > 3.0:
        raise ValueError(f'wide initialization changed control scores by {max_delta:.3f} cp')
    bce, rank, weight = source.base.objective(model(ids, material), target, active, recipe)
    loss = bce.mean() + recipe['ranking_weight'] * rank.sum() / weight.sum().clamp(min=1)
    loss.backward()
    gradients = {
        'first_layer_extra_rows': int(torch.count_nonzero(model.mix1.grad[8:])),
        'second_layer_extra_rows': int(torch.count_nonzero(model.mix2.grad[8:])),
        'output_extra_units': int(torch.count_nonzero(model.output.grad[8:])),
        'first_layer_extra_biases': int(torch.count_nonzero(model.bias1.grad[8:])),
        'second_layer_extra_biases': int(torch.count_nonzero(model.bias2.grad[8:])),
    }
    if any(count == 0 for count in gradients.values()):
        raise ValueError(f'added wide paths are not receiving gradients: {gradients}')
    model.zero_grad(set_to_none=True)
    return dict(max_abs_control_delta_cp=max_delta, mean_abs_control_delta_cp=mean_delta,
                nonzero_extra_gradient_parameters=gradients)


def compile_native():
    wide.BUILD.mkdir(parents=True, exist_ok=True)
    src = ['src/types.cpp','src/position.cpp','src/sfen.cpp','src/usi.cpp','src/movegen.cpp',
           'src/status.cpp','src/ab/state.cpp','src/ab/search.cpp','src/ab/solve.cpp']
    flags=['-O2','-std=c++17','-Wall','-Wextra',f'-DCHU_NNUE_WIDE_WIDTH={FT}']
    for name, tail in [('chushogi-ab',['-pthread','src/ab/main.cpp']),
                       ('ab-tests',['-pthread','-Isrc','tests/ab_test.cpp'])]:
        subprocess.run(['g++',*flags,*tail[:-1],'-o',str(wide.BUILD/name),*src,tail[-1]],
                       cwd=old.ROOT,check=True)


def export(arm, model, original, path):
    if arm == 'control':
        narrow.export(model, original, path)
    else:
        wide.FT = FT
        wide.export(model, original, path)


def native_scores(path, rows):
    commands=['setoption name EvalFile value '+str(path)]
    for row in rows:
        for child in row['children']:
            commands.extend(('position sfen '+child['sfen'],'eval'))
    out=subprocess.check_output([str(wide.BUILD/'chushogi-ab')],
        input='\n'.join(commands+['quit','']),text=True,cwd=old.ROOT)
    lines=[line for line in out.splitlines() if line.startswith('eval ')]
    if len(lines)!=3*len(rows):
        raise ValueError('native evaluator did not score every pilot child')
    return -np.asarray([int(line.split()[1]) for line in lines],dtype=np.int32).reshape(-1,3)


def batches(n, seed, start, stop):
    cache={}
    def order(epoch):
        if epoch not in cache:
            cache[epoch]=np.random.default_rng([seed,epoch]).permutation(n)
        return cache[epoch]
    for update in range(start,stop):
        epoch,offset=divmod(update*BATCH,n)
        ix=order(epoch)[offset:offset+BATCH]
        if len(ix)<BATCH:
            ix=np.concatenate((ix,order(epoch+1)[:BATCH-len(ix)]))
        if len(cache)>2:
            del cache[min(cache)]
        yield ix


def update(model, optimizer, tensors, ix, recipe):
    ids,y,active,material=(t[ix] for t in tensors)
    bce,rank,weight=source.base.objective(model(ids,material),y,active,recipe)
    loss=bce.mean()+recipe['ranking_weight']*rank.sum()/weight.sum().clamp(min=1)
    if not torch.isfinite(loss):
        raise ValueError('nonfinite pilot training loss')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    source.base.audit.rescale(model.output,recipe['cap_cp']/100)
    return float(loss.detach())


def optimizer_for(model, arm, recipe):
    if arm=='control':
        groups=[{'params':[model.table,model.output],'lr':recipe['learning_rate']},
                {'params':[model.mixing,model.bias],'lr':.0002}]
    else:
        groups=[{'params':[model.table,model.output],'lr':recipe['learning_rate']},
                {'params':[model.mix1,model.bias1,model.mix2,model.bias2],
                 'lr':.0002}]
    return torch.optim.Adam(groups)


def run_fit(arm, seed, train_rows, dev_rows, original, train_tensors, dev_tensors, recipe, protocol):
    folder=RUN/arm/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    checkpoint=folder/'last.pt'
    control,stack=initialize_wide(original,seed)
    model=control if arm=='control' else stack
    init_audit=None
    if arm=='wide':
        init_audit=probe_wide_initialization(control,stack,train_tensors,recipe)
    opt=optimizer_for(model,arm,recipe)
    step,seconds=0,0.
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if saved['identity']!=(protocol,arm,seed):
            raise ValueError('incompatible pilot resume checkpoint')
        model.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer'])
        step,seconds=saved['step'],saved['seconds']
    rows_out=[]
    for endpoint in ENDPOINTS:
        if endpoint<=step:
            rec=json.loads((OUT/arm/f'{seed}-step{endpoint}.json').read_text())
            rows_out.append(rec)
            continue
        start=time.monotonic()
        for ix in batches(len(train_rows),seed,step,endpoint):
            ix=torch.as_tensor(ix,dtype=torch.long)
            update(model,opt,train_tensors,ix,recipe)
            step+=1
            if step%32==0:
                tmp=checkpoint.with_suffix('.tmp')
                torch.save(dict(identity=(protocol,arm,seed),step=step,seconds=seconds+time.monotonic()-start,
                    model=model.state_dict(),optimizer=opt.state_dict()),tmp)
                tmp.replace(checkpoint)
        seconds+=time.monotonic()-start
        path=folder/f'step-{endpoint}.nnue'
        export(arm,model,original,path)
        subprocess.run([str(wide.BUILD/'ab-tests'),str(path)],cwd=old.ROOT,check=True)
        subprocess.run(['/tmp/chu-research-env/bin/python','tests/ab_export_test.py',str(path),
                        '--engine',str(wide.BUILD/'chushogi-ab')],cwd=old.ROOT,check=True)
        dev_cp=native_scores(path,dev_rows)
        train_cp=native_scores(path,train_rows)
        report=dict(protocol=protocol,arm=arm,seed=seed,step=step,fit_seconds=seconds,
            network=sha(path),training=source.grade.counts(train_rows,train_cp,recipe['temperature_cp']),
            development=source.grade.counts(dev_rows,dev_cp,recipe['temperature_cp']))
        if init_audit is not None:
            report['wide_initialization_audit']=init_audit
        (OUT/arm).mkdir(parents=True,exist_ok=True)
        save(OUT/arm/f'{seed}-step{endpoint}.json',report)
        tmp=checkpoint.with_suffix('.tmp')
        torch.save(dict(identity=(protocol,arm,seed),step=step,seconds=seconds,
            model=model.state_dict(),optimizer=opt.state_dict()),tmp)
        tmp.replace(checkpoint)
        rows_out.append(report)
        print(arm,seed,step,round(seconds,1),flush=True)
    return rows_out


def metric(result, field, index):
    groups=result[field]
    vals=np.asarray(list(groups.values()),dtype=np.float64)
    totals=vals.sum(0)
    return 100*totals[index[0]]/totals[index[1]]


def compare():
    rng=np.random.default_rng(BOOTSTRAP_SEED)
    rows=[]
    for endpoint in ENDPOINTS:
        controls=[json.loads((OUT/'control'/f'{s}-step{endpoint}.json').read_text()) for s in SEEDS]
        candidates=[json.loads((OUT/'wide'/f'{s}-step{endpoint}.json').read_text()) for s in SEEDS]
        ids=tuple(sorted(controls[0]['development'],key=int))
        a=np.stack([[controls[i]['development'][k] for k in ids] for i in range(len(SEEDS))])
        b=np.stack([[candidates[i]['development'][k] for k in ids] for i in range(len(SEEDS))])
        if not np.array_equal(a[:,:,(1,3)],b[:,:,(1,3)]):
            raise ValueError('control and wide validation denominators differ')
        def rates(x):
            per=[]
            for model in x:
                z=model.sum(0)
                per.append((100*z[0]/z[1],100*z[2]/z[3]))
            return np.mean(per,axis=0)
        point=rates(b)-rates(a)
        boot=np.empty((BOOTSTRAPS,2))
        for j in range(BOOTSTRAPS):
            sx=rng.integers(0,len(SEEDS),len(SEEDS))
            gx=rng.integers(0,len(ids),len(ids))
            estimates=[]
            for x in (a,b):
                vals=[]
                for s in sx:
                    z=x[s,gx].sum(0)
                    vals.append((100*z[0]/z[1],100*z[2]/z[3]))
                estimates.append(np.mean(vals,axis=0))
            boot[j]=estimates[1]-estimates[0]
        rows.append(dict(updates=endpoint,control=rates(a).tolist(),wide=rates(b).tolist(),
            delta_wide_minus_control_pp=point.tolist(),
            paired_bootstrap95_pp=np.quantile(boot,[.025,.975],axis=0).T.tolist(),
            seeds=list(SEEDS),development_games=len(ids)))
    save(OUT/'comparison.json',dict(driver=sha(__file__),protocol=sha(OUT/'config.json'),
        bootstrap_seed=BOOTSTRAP_SEED,replicates=BOOTSTRAPS,results=rows))
    print(json.dumps(rows,indent=2))


def main():
    global LABELS, PILOT_CONFIG, OUT, RUN, ENDPOINTS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels',type=Path,default=LABELS)
    parser.add_argument('--pilot-config',type=Path,default=PILOT_CONFIG)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--run',type=Path,default=RUN)
    parser.add_argument('--train-roots',type=int,default=256)
    parser.add_argument('--endpoints',type=int,nargs='+',default=list(ENDPOINTS),
                        help='cumulative optimizer updates at which to export and grade')
    args=parser.parse_args()
    LABELS, PILOT_CONFIG, OUT, RUN = args.labels, args.pilot_config, args.out, args.run
    ENDPOINTS = tuple(args.endpoints)
    if not ENDPOINTS or tuple(sorted(set(ENDPOINTS)))!=ENDPOINTS or ENDPOINTS[0]<1:
        raise ValueError('endpoints must be positive, unique, and increasing')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    wide.FT=FT
    OUT.mkdir(parents=True,exist_ok=True); RUN.mkdir(parents=True,exist_ok=True)
    with gzip.open(LABELS,'rt') as f:
        rows=sorted(json.load(f),key=lambda r:r['id'])
    if len(rows)<=args.train_roots or [r['id'] for r in rows]!=list(range(len(rows))):
        raise ValueError('labels must have sequential IDs and nonempty train/dev splits')
    train_rows,dev_rows=rows[:args.train_roots],rows[args.train_roots:]
    if {r['seed'] for r in train_rows}&{r['seed'] for r in dev_rows}:
        raise ValueError('teacher-842 training and validation source games overlap')
    recipe=source.read(source.base.fit.OUT/'fit/config.json')
    original=source.base.train.base.read_net(old.pilot.NET,16)
    cfg=dict(driver=sha(__file__),teacher=TEACHER,labels=sha(LABELS),pilot_config=sha(PILOT_CONFIG),
        source_games=f'game-disjoint {len(train_rows)} train / {len(dev_rows)} validation',
        updates_per_epoch=(len(train_rows)+BATCH-1)//BATCH,features='signed piece-square',ft=FT,
        comparison='8-unit CHUNN006 versus 32x32 CHUNN007; active randomized wide paths with bounded initial perturbation',
        wide_initialization='seeded random added paths; +/-0.001 output weights; gradient smoke test',
        optimizer='Adam, table/output LR .002, mixer LR .0002',batch_roots=BATCH,
        endpoints=list(ENDPOINTS),seeds=list(SEEDS),recipe={k:recipe[k] for k in
            ('temperature_cp','ranking_weight','cap_cp')},torch=str(torch.__version__),device='cpu',
        trainer_source=sha(__file__),initial_network=sha(old.pilot.NET),cpu=30)
    manifest(OUT,cfg)
    protocol=sha(OUT/'config.json')
    train_tensors=source.tensors(train_rows,original)
    dev_tensors=source.tensors(dev_rows,original)
    compile_native()
    for seed in SEEDS:
        for arm in ('control','wide'):
            run_fit(arm,seed,train_rows,dev_rows,original,train_tensors,dev_tensors,recipe,protocol)
    compare()


if __name__=='__main__':
    main()
