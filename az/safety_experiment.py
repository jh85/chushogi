#!/usr/bin/env python3
"""Sequential matched continuations testing self-play sampling/target safety.

Preparation freezes Python and both engines. --launch starts a dedicated,
user-owned supervisord; its worker snapshots replay, runs both branches,
plays a paired tournament, audits generated games, and writes report.json.
No production defaults are changed and no existing job is stopped.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time

from fork_training import prepare, sha256
from royal_safety_audit import audit_job, summarize_rows
from simulation_budget_experiment import running_workloads
from value_target_experiment import save

ROOT=Path(__file__).resolve().parents[1]


def prepare_branches(source, iteration, out, binary, iterations=20):
    cfg=json.loads((source/'loop_config.json').read_text())
    shared=dict(root_policy_temp=cfg['root_policy_temp'],strength_every=0)
    specs=[dict(name=name,safe_sampling=enabled,safe_policy=enabled,**shared)
           for name,enabled in [('baseline',False),('safety',True)]]
    return prepare(source,iteration,out,binary,iterations,specs,44,2,4)


def validate_training(run, source_iteration, iterations, enabled):
    """Validate complete generated games and measure exact record counts."""
    games=positions=trainable=plies=0
    for iteration in range(source_iteration+1,source_iteration+iterations+1):
        files=sorted((run/'games'/f'iter_{iteration:06d}').rglob('game_*.json'))
        if len(files)!=88:raise RuntimeError(f'{run}: iteration {iteration} has {len(files)} games, expected 88')
        for path in files:
            rec=json.loads(path.read_text())
            meta=rec['selfplay']
            if meta.get('safe_sampling') is not enabled or meta.get('safe_policy') is not enabled:
                raise RuntimeError(f'Incorrect safety metadata: {path}')
            if len(rec['samples'])!=len(rec['moves']):raise RuntimeError(f'Incomplete record: {path}')
            games+=1;positions+=len(rec['samples']);plies+=len(rec['moves'])
            trainable+=sum(s['ply']>=4 for s in rec['samples'])
    return dict(games=games,positions=positions,trainable_positions=trainable,
                mean_plies=plies/games)


def paired_report(records, baseline, candidate, pairs, seed):
    """Resample whole two-color opening pairs, never individual games."""
    import numpy as np
    grouped=defaultdict(list)
    for rec in records:
        if rec['earlier']!=str(baseline) or rec['later']!=str(candidate):
            raise ValueError('Unexpected checkpoint ordering in primary tournament')
        if rec['score'] not in (0,.5,1):raise ValueError('Invalid game score')
        grouped[rec['pair']].append(rec)
    if set(grouped)!=set(range(pairs)) or any(len(rows)!=2 or {r['color'] for r in rows}!={0,1}
                                            for rows in grouped.values()):
        raise ValueError('Incomplete or duplicated color-paired openings')
    scores=np.array([sum(r['score'] for r in grouped[i])/2 for i in range(pairs)])
    rng=np.random.default_rng(seed)
    boot=np.concatenate([scores[rng.integers(0,pairs,(2000,pairs))].mean(axis=1) for _ in range(25)])
    interval=np.quantile(boot,[.025,.975]).tolist()
    return dict(candidate='safety',opponent='baseline',games=len(records),opening_pairs=pairs,
        wins=sum(r['score']==1 for r in records),draws=sum(r['score']==.5 for r in records),
        losses=sum(r['score']==0 for r in records),score=float(scores.mean()),
        paired_bootstrap_95_interval=interval,
        evidence=('safety_favored' if interval[0]>.5 else 'baseline_favored' if interval[1]<.5 else 'inconclusive'),
        method='Percentile bootstrap over whole opening pairs; 50000 resamples.',
        limitations='Fixed checkpoints and one training seed; interval measures opening variation, not training-seed variation.')


def audit_branches(manifest, out, binary, positions, seed):
    out.mkdir();jobs=[];selection={};first=manifest['source_iteration']+1
    last=manifest['source_iteration']+manifest['pilot_iterations']
    for branch in manifest['branches']:
        name=branch['name'];run=Path(branch['run_dir']);rng=random.Random(seed)
        # Audit only newly generated data, never inherited replay.
        files=sorted(p for i in range(first,last+1)
                     for p in (run/'games'/f'iter_{i:06d}').rglob('game_*.json'))
        chosen=rng.sample(files,min(20,len(files)));data={p:json.loads(p.read_text()) for p in chosen}
        pool=[(p,s['ply']) for p in chosen for s in data[p]['samples']]
        sampled=rng.sample(pool,min(positions,len(pool)));perfile=defaultdict(set)
        for p,ply in sampled:perfile[p].add(ply)
        jobs.extend((name,p,data[p],plies) for p,plies in perfile.items())
        selection[name]=dict(available_games=len(files),selected_games=list(map(str,chosen)),
            sampled_positions=len(sampled),pool_positions=len(pool))
    save(out/'selection.json',selection);rows=[]
    with (out/'positions.jsonl').open('w') as log:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for batch in pool.map(lambda job:audit_job(job,binary,out),jobs):
                rows.extend(batch)
                for row in batch:log.write(json.dumps(row)+'\n')
                log.flush()
    report=dict(probe_depth=3,probe_nodes=2000,
        summary={name:summarize_rows([r for r in rows if r['group']==name]) for name in selection},
        limitations=['Positions sampled uniformly within 20 randomly selected new games per branch; not a census.',
            'Re-proved losses are fresh bounded probes, not original search verdicts.',
            'Only played, visit-argmax and individual >=10% policy entries are probed.',
            'An unproved nonhanging alternative may still be losing; tiny unsafe policy entries are not measured.'])
    save(out/'summary.json',report)
    return report


def evaluation_command(out, manifest, protocol):
    final=manifest['source_iteration']+manifest['pilot_iterations']
    paths=[str(Path(b['run_dir'])/'ckpt'/f'iter_{final:04d}.pt') for b in manifest['branches']]
    return [protocol['python'],str(ROOT/'az/checkpoint_tournament.py'),'--checkpoints',*paths,
        '--pairs',str(protocol['pairs']),'--seed',str(protocol['opening_seed']),'--opening-plies','8',
        '--sims','1024','--mate-nodes','5000','--probe-depth','3','--probe-nodes','2000',
        '--proof-aware','--royal-filter','--workers','44','--eval-max-batch','128',
        '--eval-batch-wait-ms','1','--eval-tcp-nodelay','--az',str(out/'bin/chushogi-az'),
        '--gen',str(out/'bin/chushogi-gen'),'--out',str(out/'final_strength')]


def supervise(out):
    protocol=json.loads((out/'protocol.json').read_text());status=out/'status.json'
    if status.exists():raise RuntimeError('Experiment already started; inspect status instead of restarting')
    state=dict(status='preparing_replay',pid=os.getpid(),started_at=time.time(),branches={})
    save(status,state);proc=None;active=None;training=False
    def stop(signum,frame):raise SystemExit(f'signal {signum}')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','CHUSHOGI_EVAL_POLICY':'legal'}
    try:
        if running_workloads():raise RuntimeError('Competing training/evaluation job')
        source=Path(protocol['source']);iteration=protocol['iteration'];count=protocol['iterations']
        if sha256(source/'ckpt'/f'iter_{iteration:04d}.pt')!=protocol['checkpoint_sha256']:
            raise RuntimeError('Source checkpoint changed')
        print('Copying and verifying identical replay/checkpoint snapshots...',flush=True)
        manifest=prepare_branches(source,iteration,out/'branches',out/'bin/chushogi-az',count)
        order=['baseline','safety'];random.Random(protocol['order_seed']).shuffle(order)
        manifest.update(experiment='selfplay_royal_safety',run_order=order,
            equal_budget='Same iterations, games and optimizer updates; report unequal time and positions.',
            protocol=protocol)
        save(out/'manifest.json',manifest)
        command=evaluation_command(out,manifest,protocol);save(out/'evaluation_command.json',command)
        import torch
        for name in order:
            if running_workloads():raise RuntimeError('Competing job before branch')
            branch=next(b for b in manifest['branches'] if b['name']==name)
            active=Path(branch['run_dir'])
            info=dict(status='training',started_at=time.time())
            state.update(status='training',active_branch=name,run_order=order)
            state['branches'][name]=info;save(status,state)
            print(f'Starting {name}: {count} iterations, step {protocol["start_step"]} to {protocol["end_step"]}',flush=True)
            training=True
            with (active/'console.log').open('w') as log:
                proc=subprocess.Popen(branch['command'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                                      env=env,start_new_session=True)
                info['pid']=proc.pid;save(status,state);code=proc.wait()
            training=False
            info['training_finished_at']=time.time()
            if code or (active/'STOP').exists():raise RuntimeError(f'{name} failed/stopped')
            final=active/'ckpt'/f'iter_{iteration+count:04d}.pt'
            checkpoint=torch.load(final,map_location='cpu',weights_only=True)
            if checkpoint['step']!=protocol['end_step'] or checkpoint['optimizer'].get('kind')!='muon_adamw':
                raise RuntimeError('Final checkpoint step or optimizer mismatch')
            if checkpoint['optimizer']['muon_updates']!=protocol['start_muon_updates']+200*count:
                raise RuntimeError('Muon update count did not continue')
            del checkpoint
            if not (active/'loop.log').read_text().rstrip().endswith('[loop] finished'):
                raise RuntimeError('Unclean training completion')
            metrics=validate_training(active,iteration,count,name=='safety')
            seconds=info['training_finished_at']-info['started_at']
            info.update(status='complete',checkpoint=str(final),step=protocol['end_step'],
                training_seconds=seconds,seconds_per_iteration=seconds/count,
                positions_per_second=metrics['positions']/seconds,**metrics)
            save(status,state)
        if running_workloads():raise RuntimeError('Competing job before evaluation')
        active=None;state.pop('active_branch',None)
        state.update(status='evaluating',evaluation_started_at=time.time());save(status,state)
        print(f'Starting {2*protocol["pairs"]}-game paired evaluation with identical root safety for both players.',flush=True)
        with (out/'final_strength.log').open('w') as log:
            proc=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                                  env=env,start_new_session=True)
            state['evaluation_pid']=proc.pid;save(status,state)
            if proc.wait():raise RuntimeError('Tournament failed')
        records=[json.loads(p.read_text()) for p in sorted((out/'final_strength').glob('game_*.json'))]
        baseline=state['branches']['baseline']['checkpoint'];candidate=state['branches']['safety']['checkpoint']
        strength=paired_report(records,baseline,candidate,protocol['pairs'],protocol['opening_seed'])
        save(out/'final_strength/paired_analysis.json',strength)
        state.update(status='auditing',evaluation_finished_at=time.time());save(status,state)
        audit=audit_branches(manifest,out/'safety_audit',out/'bin/chushogi-az',
                             protocol['audit_positions'],protocol['audit_seed'])
        a,b=(state['branches'][n] for n in ('baseline','safety'))
        report=dict(strength=strength,training=state['branches'],safety_audit=audit,
            safety_training_time_ratio=b['training_seconds']/a['training_seconds'],
            safety_position_throughput_ratio=b['positions_per_second']/a['positions_per_second'],
            next_step='Review strength, tactical rates and cost. Confirm promising results with fresh openings; no automatic production switch.',
            limitations=['One training seed, sequential runs; equal games/updates do not imply equal time or positions.',
                'Tests sampling exclusion and policy filtering together, not their separate effects.',
                'Inherited replay is identical and unchanged; filtered targets enter through new games.'])
        save(out/'report.json',report)
        state.update(status='complete',finished_at=time.time(),report=str(out/'report.json'));save(status,state)
        print(json.dumps(strength,indent=2),flush=True)
    except BaseException as error:
        if proc is not None and proc.poll() is None:
            if training and active is not None:
                (active/'STOP').write_text('Safety experiment stopped; finish iteration\n')
                state['status']='stopping_at_iteration_boundary';save(status,state)
                proc.wait()
            else:
                os.killpg(proc.pid,signal.SIGTERM);proc.wait()
        state.update(status='failed',error=str(error),finished_at=time.time());save(status,state)
        raise


def launch_managed(out, command=None, program='royal-safety'):
    """A dedicated unprivileged supervisor owns the long-running worker."""
    executable=shutil.which('supervisord')
    if not executable:raise RuntimeError('supervisord is required to launch')
    identity=out/('protocol.json' if (out/'protocol.json').exists() else 'manifest.json')
    socket=f'/tmp/chushogi-safety-{sha256(identity)[:12]}.sock'
    if command is None:
        command=[sys.executable,str(out/'source/az/safety_experiment.py'),'--out',str(out),'--supervise']
    import shlex
    config=f'''[unix_http_server]
file={socket}
chmod=0700
[supervisord]
logfile={out}/supervisord.log
pidfile={out}/supervisord.pid
childlogdir={out}
[rpcinterface:supervisor]
supervisor.rpcinterface_factory=supervisor.rpcinterface:make_main_rpcinterface
[supervisorctl]
serverurl=unix://{socket}
[program:{program}]
command={shlex.join(command)}
directory={out}
autostart=true
autorestart=false
startsecs=1
startretries=0
stopwaitsecs=7200
redirect_stderr=true
stdout_logfile={out}/supervisor.log
stdout_logfile_maxbytes=0
environment=OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",CHUSHOGI_EVAL_POLICY="legal"
'''
    (out/'supervisor.conf').write_text(config)
    subprocess.run([executable,'-c',str(out/'supervisor.conf')],check=True)
    print(f'Launched managed experiment. Status: {out}/status.json',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path)
    ap.add_argument('--iteration',type=int,default=422)
    ap.add_argument('--iterations',type=int,default=20)
    ap.add_argument('--az',type=Path,default=ROOT/'chushogi-az')
    ap.add_argument('--gen',type=Path,default=ROOT/'chushogi-gen')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--pairs',type=int,default=200)
    ap.add_argument('--order-seed',type=int,default=20261111)
    ap.add_argument('--opening-seed',type=int,default=202611110)
    ap.add_argument('--audit-seed',type=int,default=202611111)
    ap.add_argument('--audit-positions',type=int,default=5000)
    ap.add_argument('--launch',action='store_true')
    ap.add_argument('--supervise',action='store_true',help=argparse.SUPPRESS)
    a=ap.parse_args();out=a.out.resolve()
    if a.supervise:supervise(out);return
    if not a.source or a.iteration<0 or min(a.iterations,a.pairs,a.audit_positions)<=0:
        ap.error('source and positive iteration/pair/audit counts required')
    if running_workloads():raise RuntimeError('Other training/evaluation jobs are active')
    import torch
    source=a.source.resolve(strict=True);binary=a.az.resolve(strict=True);generator=a.gen.resolve(strict=True)
    cfg=json.loads((source/'loop_config.json').read_text())
    expected=dict(train_steps=200,train_batch=256,sims=1024,temp_plies=-1,root_policy_temp=1.25,
        optimizer='muon_adamw',value_target='a0gb',mate_nodes=5000,probe_depth=3,probe_nodes=2000,
        dynamic_games=True,workers=44,games=2,eval_servers=4)
    if any(cfg.get(k)!=v for k,v in expected.items()):raise ValueError('Source training scheme differs from the planned comparison')
    cp=source/'ckpt'/f'iter_{a.iteration:04d}.pt'
    initial=torch.load(cp,map_location='cpu',weights_only=True)
    if initial['optimizer'].get('kind')!='muon_adamw':raise ValueError('Expected hybrid optimizer state')
    start=int(initial['step']);muon=int(initial['optimizer']['muon_updates']);del initial
    out.mkdir(parents=True,exist_ok=False);code=out/'source/az';code.mkdir(parents=True)
    for path in (ROOT/'az').glob('*.py'):shutil.copy2(path,code/path.name)
    (out/'bin').mkdir();shutil.copy2(binary,out/'bin/chushogi-az');shutil.copy2(generator,out/'bin/chushogi-gen')
    protocol=dict(source=str(source),iteration=a.iteration,iterations=a.iterations,start_step=start,
        end_step=start+200*a.iterations,start_muon_updates=muon,python=sys.executable,
        checkpoint_sha256=sha256(cp),engine_sha256=sha256(out/'bin/chushogi-az'),
        generator_sha256=sha256(out/'bin/chushogi-gen'),pytorch_version=str(torch.__version__),
        python_source_sha256={p.name:sha256(p) for p in sorted(code.glob('*.py'))},
        order_seed=a.order_seed,opening_seed=a.opening_seed,audit_seed=a.audit_seed,
        pairs=a.pairs,audit_positions=a.audit_positions,evaluation_proof_aware=True,evaluation_royal_filter=True)
    save(out/'protocol.json',protocol)
    if a.launch:launch_managed(out)
    else:print(f'Frozen experiment prepared: {out}. Run its source/az/safety_experiment.py --out {out} --supervise to execute.')


if __name__=='__main__':main()
