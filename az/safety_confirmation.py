#!/usr/bin/env python3
"""Confirm the same safety/baseline checkpoints with fresh paired openings."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def save(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def fresh_seed(seed,pairs,original_seed,original_pairs):
    if seed<0 or pairs<=0:raise ValueError('Nonnegative seed and positive pair count required')
    if not (seed+pairs<=original_seed or seed>=original_seed+original_pairs):
        raise ValueError('Opening seed ranges overlap the original tournament')


def prepare_confirmation(source,out,seed=202611500,pairs=200):
    source=source.resolve(strict=True);out=out.resolve()
    config=json.loads((source/'final_strength/config.json').read_text())
    protocol=json.loads((source/'protocol.json').read_text())
    if json.loads((source/'status.json').read_text())['status']!='complete':
        raise ValueError('Original experiment is not complete')
    fresh_seed(seed,pairs,config['seed'],config['pairs'])
    if not config.get('proof_aware') or not config.get('royal_filter'):
        raise ValueError('Original tournament must enable both tactical protections')
    files=[(Path(config['az']),protocol['engine_sha256']),
           (Path(config['gen']),protocol['generator_sha256'])]
    files.extend((source/'source/az'/name,digest) for name,digest in protocol['python_source_sha256'].items())
    for path,digest in files:
        if sha256(path)!=digest:raise RuntimeError(f'Frozen artifact changed: {path}')
    checkpoints=[str(Path(p).resolve(strict=True)) for p in config['checkpoints']]
    if len(checkpoints)!=2:raise ValueError('Expected exactly two final checkpoints')
    expected=[str(source/'branches'/name/'ckpt/iter_0442.pt') for name in ('baseline','safety')]
    if checkpoints!=expected:raise ValueError('Unexpected baseline/safety checkpoint ordering')
    python=protocol['python'];command=[python,str(source/'source/az/checkpoint_tournament.py'),
        '--checkpoints',*checkpoints,'--pairs',str(pairs),'--seed',str(seed)]
    for key in ('opening_plies','sims','mate_nodes','probe_depth','probe_nodes','workers',
                'eval_max_batch','eval_batch_wait_ms','az','gen'):
        command.extend(['--'+key.replace('_','-'),str(config[key])])
    for key in ('eval_tcp_nodelay','proof_aware','royal_filter'):
        if config[key]:command.append('--'+key.replace('_','-'))
    command.extend(['--out',str(out/'strength')])
    result=dict(source=str(source),python=python,command=command,seed=seed,pairs=pairs,
        checkpoint_sha256={p:sha256(p) for p in checkpoints},
        original_seed=config['seed'],original_pairs=config['pairs'],checkpoints=checkpoints,
        original_config=config,analysis='Fresh confirmation is primary; combined analysis is secondary.')
    out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(Path(__file__),out/'worker.py')
    save(out/'protocol.json',result);save(out/'evaluation_command.json',command)
    return result


def run(out):
    p=json.loads((out/'protocol.json').read_text());source=Path(p['source'])
    sys.path.insert(0,str(source/'source/az'))
    from safety_experiment import paired_report
    from simulation_budget_experiment import running_workloads
    status=out/'status.json'
    if status.exists():raise RuntimeError('Confirmation already started; inspect status instead of restarting')
    state=dict(status='starting',pid=os.getpid(),started_at=time.time(),games=2*p['pairs'])
    save(status,state);proc=None
    def stop(signum,frame):raise SystemExit(f'signal {signum}')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        if running_workloads():raise RuntimeError('Other training/evaluation workloads are active')
        for path,digest in p['checkpoint_sha256'].items():
            if sha256(path)!=digest:raise RuntimeError(f'Checkpoint changed: {path}')
        state['status']='evaluating';save(status,state)
        with (out/'tournament.log').open('w') as log:
            proc=subprocess.Popen(p['command'],stdout=log,stderr=subprocess.STDOUT,
                start_new_session=True,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
                                           'CHUSHOGI_EVAL_POLICY':'legal'})
            state['evaluation_pid']=proc.pid;save(status,state)
            if proc.wait():raise RuntimeError('Confirmation tournament failed; inspect tournament.log')
        records=[json.loads(f.read_text()) for f in sorted((out/'strength').glob('game_*.json'))]
        paired={}
        for r in records:
            opening=r['moves'][:p['original_config']['opening_plies']]
            if r['pair'] in paired and paired[r['pair']]!=opening:
                raise RuntimeError('Different openings within a color pair')
            paired[r['pair']]=opening
        baseline,candidate=p['checkpoints']
        report=paired_report(records,baseline,candidate,p['pairs'],p['seed'])
        save(out/'paired_analysis.json',report)
        old=[json.loads(f.read_text()) for f in sorted((source/'final_strength').glob('game_*.json'))]
        paired_report(old,baseline,candidate,p['original_pairs'],p['original_seed'])
        combined=old+[{**r,'pair':r['pair']+p['original_pairs']} for r in records]
        secondary=paired_report(combined,baseline,candidate,p['pairs']+p['original_pairs'],p['seed'])
        secondary['analysis']='Secondary pooled result; assess fresh confirmation separately.'
        save(out/'combined_analysis.json',secondary)
        state.update(status='complete',finished_at=time.time(),report=str(out/'paired_analysis.json'))
        save(status,state);print(json.dumps(report,indent=2),flush=True)
    except BaseException as error:
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM);proc.wait()
        state.update(status='failed',error=str(error),finished_at=time.time());save(status,state)
        raise


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,default=ROOT/'az/data/royal_safety_experiment_84600')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--seed',type=int,default=202611500)
    ap.add_argument('--pairs',type=int,default=200)
    ap.add_argument('--launch',action='store_true')
    ap.add_argument('--run',action='store_true',help=argparse.SUPPRESS)
    a=ap.parse_args();out=a.out.resolve()
    if a.run:run(out);return
    from simulation_budget_experiment import running_workloads
    if running_workloads():raise RuntimeError('Other training/evaluation workloads are active')
    prepare_confirmation(a.source,out,a.seed,a.pairs)
    if a.launch:
        from safety_experiment import launch_managed
        launch_managed(out,[sys.executable,str(out/'worker.py'),'--out',str(out),'--run'],
                       program='safety-confirmation')
    else:print(f'Prepared: {out}')


if __name__=='__main__':main()
