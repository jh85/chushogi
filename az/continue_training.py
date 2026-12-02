#!/usr/bin/env python3
"""Continue a completed checkpoint in blocks, evaluating after each block."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from fork_training import prepare,sha256
from value_target_experiment import save
from simulation_budget_experiment import running_workloads

ROOT=Path(__file__).resolve().parent.parent


def block_command(command, count):
    result=list(command)
    result[result.index('--iterations')+1]=str(count)
    return result


def safety_settings(config, sampling=None, policy=None):
    return dict(safe_sampling=bool(config.get('safe_sampling',False) if sampling is None else sampling),
                safe_policy=bool(config.get('safe_policy',False) if policy is None else policy))


def evaluation_command(out, manifest, end, count, block):
    protocol=manifest['continuation'];run=Path(manifest['branches'][0]['run_dir'])
    candidates=[str(run/'ckpt/anchor.pt'),str(run/'ckpt'/f'iter_{end-count:04d}.pt'),
                str(run/'ckpt'/f'iter_{end:04d}.pt')]
    # Each block uses 50 distinct opening seeds, disjoint from the next block.
    seed=protocol.get('evaluation_seed',20261108)+(block-1)*50
    return [protocol['python'],protocol.get('tournament',str(ROOT/'az/checkpoint_tournament.py')),
        '--checkpoints',*candidates,'--pairs','50','--sims','1024','--workers','44',
        '--seed',str(seed),'--mate-nodes','5000','--probe-depth','3','--probe-nodes','2000',
        '--eval-max-batch','128','--eval-batch-wait-ms','1','--eval-tcp-nodelay',
        *(['--proof-aware'] if protocol.get('proof_aware_eval',False) else []),
        *(['--royal-filter'] if protocol.get('royal_filter_eval',False) else []),
        '--az',str(out/'bin/chushogi-az'),'--gen',protocol['generator'],
        '--out',str(run/'strength'/f'iter_{end:06d}')]


def supervise(out):
    manifest=json.loads((out/'manifest.json').read_text())
    branch=manifest['branches'][0];run=Path(branch['run_dir'])
    protocol=manifest['continuation']
    total=manifest['pilot_iterations'];completed=0
    state=dict(status='starting',pid=os.getpid(),started_at=time.time(),
               completed_iterations=0,total_iterations=total,blocks=[])
    status=out/'status.json';proc=None;training=False
    if status.exists():raise RuntimeError('Continuation already started; inspect status before resuming')
    def stop(signum,frame):raise SystemExit(f'signal {signum}')
    signal.signal(signal.SIGTERM,stop)
    env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','CHUSHOGI_EVAL_POLICY':'legal'}
    try:
        save(status,state)
        while completed<total:
            if (run/'STOP').exists():
                state['status']='stopped_at_iteration_boundary';save(status,state);return
            if running_workloads():raise RuntimeError('competing training/evaluation workload')
            count=min(protocol['evaluate_every'],total-completed)
            end=manifest['source_iteration']+completed+count
            info=dict(first_iteration=manifest['source_iteration']+completed+1,
                      last_iteration=end,started_at=time.time())
            state.update(status='training',active_block=len(state['blocks'])+1)
            state['blocks'].append(info);save(status,state)
            command=block_command(branch['command'],count)
            with (run/'console.log').open('a') as log:
                training=True
                proc=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                info['training_pid']=proc.pid;save(status,state)
                code=proc.wait()
            training=False
            if code:raise RuntimeError('training failed; inspect main/console.log')
            if (run/'STOP').exists():
                state['status']='stopped_at_iteration_boundary';save(status,state);return
            import torch
            checkpoint=run/'ckpt'/f'iter_{end:04d}.pt'
            ckpt=torch.load(checkpoint,map_location='cpu',weights_only=True)
            expected=protocol['start_step']+(completed+count)*200
            if ckpt['step']!=expected or ckpt['optimizer'].get('kind')!='muon_adamw':
                raise RuntimeError('checkpoint step or hybrid optimizer mismatch')
            if ckpt['optimizer']['muon_updates']!=protocol['start_muon_updates']+(completed+count)*200:
                raise RuntimeError('Muon update counter did not continue correctly')
            del ckpt
            for iteration in range(manifest['source_iteration']+completed+1,end+1):
                games=list((run/'games'/f'iter_{iteration:06d}').rglob('game_*.json'))
                if len(games)!=88:
                    raise RuntimeError('incomplete self-play iteration')
                for path in games:
                    # Safety metadata is the first line; avoid decoding all position data.
                    with path.open() as record:first=record.readline().rstrip().removesuffix(',')
                    meta=json.loads(first+'}')['selfplay']
                    for key in ('safe_sampling','safe_policy'):
                        if bool(meta.get(key,False))!=branch['settings'][key]:
                            raise RuntimeError(f'Incorrect {key} in {path}')
            info.update(training_finished_at=time.time(),step=expected,checkpoint=str(checkpoint))
            completed+=count;state['completed_iterations']=completed;save(status,state)
            if running_workloads():raise RuntimeError('competing workload before evaluation')
            evaluation=evaluation_command(out,manifest,end,count,len(state['blocks']))
            (run/'strength').mkdir(exist_ok=True)
            save(out/f'evaluation_{end:06d}_command.json',evaluation)
            state['status']='evaluating';save(status,state)
            with (run/f'strength_{end:06d}.log').open('w') as log:
                proc=subprocess.Popen(evaluation,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                info['evaluation_pid']=proc.pid;save(status,state)
                code=proc.wait()
            if code:raise RuntimeError('evaluation failed; inspect strength log')
            info.update(finished_at=time.time(),summary=str(run/'strength'/f'iter_{end:06d}'/'summary.json'))
            save(status,state)
        state.update(status='complete',finished_at=time.time());state.pop('active_block',None)
        save(status,state)
    except BaseException as error:
        if proc is not None and proc.poll() is None:
            if training:
                (run/'STOP').write_text('supervisor stopped; finish iteration\n')
                state['status']='stopping_at_iteration_boundary';save(status,state);proc.wait()
            else:os.killpg(proc.pid,signal.SIGTERM);proc.wait()
        state.update(status='failed',error=str(error),finished_at=time.time());save(status,state)
        raise


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path)
    ap.add_argument('--iteration',type=int,default=222)
    ap.add_argument('--iterations',type=int,default=100)
    ap.add_argument('--evaluate-every',type=int,default=20)
    ap.add_argument('--safe-sampling',action=argparse.BooleanOptionalAction,default=None)
    ap.add_argument('--safe-policy',action=argparse.BooleanOptionalAction,default=None)
    ap.add_argument('--proof-aware-eval',action='store_true')
    ap.add_argument('--royal-filter-eval',action='store_true')
    ap.add_argument('--evaluation-seed',type=int,default=20261108)
    ap.add_argument('--seed',type=int,help='fresh self-play/training seed; default inherits the source run')
    ap.add_argument('--check',action='store_true',help='validate inputs and print plan without copying or launching')
    ap.add_argument('--az',type=Path)
    ap.add_argument('--gen',type=Path,default=ROOT/'chushogi-gen')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--supervise',action='store_true',help=argparse.SUPPRESS)
    a=ap.parse_args();out=a.out.resolve()
    if a.supervise:supervise(out);return
    if not a.source or not a.az or a.iteration<0 or min(a.iterations,a.evaluate_every)<=0:
        ap.error('source/az required; counts must be positive')
    if a.seed is not None and a.seed<0:
        ap.error('seed must be nonnegative')
    if running_workloads():raise RuntimeError('other training/evaluation jobs are active')
    import torch
    source=a.source.resolve(strict=True);binary=a.az.resolve(strict=True);generator=a.gen.resolve(strict=True)
    config=json.loads((source/'loop_config.json').read_text())
    if config['train_steps']!=200:raise ValueError('Continuation expects 200 updates per iteration')
    safety=safety_settings(config,a.safe_sampling,a.safe_policy)
    seed=config.get('seed',1) if a.seed is None else a.seed
    ckpt=torch.load(source/'ckpt'/f'iter_{a.iteration:04d}.pt',map_location='cpu',weights_only=True)
    if ckpt['optimizer'].get('kind')!='muon_adamw':raise ValueError('expected hybrid checkpoint')
    start_step=int(ckpt['step']);muon_updates=int(ckpt['optimizer']['muon_updates'])
    del ckpt
    if out.exists():raise ValueError(f'Output already exists: {out}')
    plan=dict(source=str(source),checkpoint=f'iter_{a.iteration:04d}.pt',start_step=start_step,
        end_step=start_step+200*a.iterations,iterations=a.iterations,evaluate_every=a.evaluate_every,
        workers=44,eval_servers=4,**safety,proof_aware_eval=a.proof_aware_eval,
        royal_filter_eval=a.royal_filter_eval,evaluation_seed=a.evaluation_seed,seed=seed,out=str(out))
    if a.check:
        print(json.dumps(plan,indent=2));return
    print('Copying and verifying the checkpoint and complete replay history...',flush=True)
    # Historical game records are immutable inputs. Hardlink them into the
    # continuation so a full replay snapshot does not consume another copy's
    # disk blocks; each new iteration gets its own new files.
    m=prepare(source,a.iteration,out,binary,a.iterations,workers=44,games=2,eval_servers=4,
        hardlink_replay=True,
        branch_specs=[dict(name='main',optimizer='muon_adamw',muon_lr_scale=1.,muon_warmup_steps=50,
            value_target='a0gb',sims=1024,root_policy_temp=1.25,temp_plies=-1,strength_every=0,
            dynamic_games=True,eval_max_batch=128,eval_batch_wait_ms=1.,eval_tcp_nodelay=True,seed=seed,**safety)])
    shutil.copy2(generator,out/'bin/chushogi-gen')
    code=out/'source/az';code.mkdir(parents=True)
    for path in (ROOT/'az').glob('*.py'):shutil.copy2(path,code/path.name)
    m['branches'][0]['command'][1]=str(code/'run_loop.py')
    m['continuation']=dict(start_step=start_step,end_step=start_step+200*a.iterations,
        start_muon_updates=muon_updates,evaluate_every=a.evaluate_every,python=sys.executable,
        generator=str(out/'bin/chushogi-gen'),generator_sha256=sha256(out/'bin/chushogi-gen'),
        tournament=str(code/'checkpoint_tournament.py'),
        proof_aware_eval=a.proof_aware_eval,royal_filter_eval=a.royal_filter_eval,evaluation_seed=a.evaluation_seed,seed=seed,
        python_source_sha256={p.name:sha256(p) for p in sorted(code.glob('*.py'))},
        notes='Full original replay and both optimizer states retained. Evaluations after each completed block; no automatic best-checkpoint rollback.')
    save(out/'manifest.json',m)
    blocks=(a.iterations-1)//a.evaluate_every+1
    save(out/'evaluation_command.json',evaluation_command(out,m,a.iteration+a.iterations,
         a.iterations-(blocks-1)*a.evaluate_every,blocks))
    from safety_experiment import launch_managed
    launch_managed(out,[sys.executable,str(code/Path(__file__).name),'--out',str(out),'--supervise'],
                   program='selfplay-training')
    print(f'{a.iterations} iterations: steps {start_step} to {start_step+200*a.iterations}')

if __name__=='__main__':main()
