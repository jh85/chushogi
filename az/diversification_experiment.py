#!/usr/bin/env python3
"""Matched 0%/100% full-history starts, sequential training and fresh evaluation."""
import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import random
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

from diversified_starts import history_id, load_bank
from eval_match import INITIAL, Player
from fork_training import prepare, sha256
from safety_experiment import launch_managed, paired_report
from simulation_budget_experiment import running_workloads
from value_target_experiment import save

ROOT = Path(__file__).resolve().parents[1]


def candidate_histories(source, iteration, limit, seed):
    """At most two well-separated candidates per recent source game."""
    files = [p for i in range(max(0,iteration-39),iteration+1)
             for p in (source/'games'/f'iter_{i:06d}').rglob('game_*.json')]
    rng = random.Random(seed); rng.shuffle(files)
    result = []
    for path in files:
        record = json.loads(path.read_text())
        if record['initial'] != INITIAL:
            continue
        for lo, hi in ((40,139),(140,240)):
            eligible = [s['ply'] for s in record['samples']
                        if lo <= s['ply'] <= hi and .3 <= s['rootq'] <= .7
                        and not any(base64.b64decode(s['planes'])[79*18:81*18])]
            if not eligible:
                continue
            ply = rng.choice(eligible); moves = record['moves'][:ply]
            result.append(dict(id=history_id(INITIAL,moves),initial=INITIAL,
                moves=moves,source_game=str(path),source_ply=ply))
            if len(result) >= limit:
                return result
    return result


def acceptable(analysis):
    return (math.isfinite(analysis['root_score']) and .4 <= analysis['root_score'] <= .6
            and not analysis['proven_mate'] and not analysis['all_root_moves_lost']
            and analysis['root_prior_occurrences'] == 0
            and any(m['move']==analysis['best_move'] and not m['direct_repetition_draw']
                    for m in analysis['moves']))


def build_bank(out, protocol, state):
    state.update(status='selecting_start_candidates'); save(out/'status.json',state)
    candidates = candidate_histories(Path(protocol['source']),protocol['iteration'],
                                    protocol['candidate_limit'],protocol['bank_seed'])
    if len(candidates) < protocol['bank_size']:
        raise RuntimeError('Too few candidate histories; no training has started')
    save(out/'start_candidates.json',candidates)
    state.update(status='evaluating_start_candidates',candidate_count=len(candidates))
    save(out/'status.json',state)
    pending = queue.Queue()
    for candidate in candidates:
        pending.put(candidate)
    progress_lock=threading.Lock()
    progress=dict(evaluated=0,accepted=0,total=len(candidates),started_at=time.time())
    servers, logs, ports = [], [], []
    env = {**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','CHUSHOGI_EVAL_POLICY':'legal'}
    try:
        for i in range(4):
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',0)); port=sock.getsockname()[1]
            ports.append(port)
            log=(out/f'bank_server_{i}.log').open('w'); logs.append(log)
            servers.append(subprocess.Popen([protocol['python'],str(out/'source/az/eval_server.py'),
                '--checkpoint',protocol['checkpoint'],'--port',str(port),'--max-batch','128',
                '--batch-wait-ms','1','--tcp-nodelay'],stdout=log,stderr=subprocess.STDOUT,env=env))
        deadline=time.monotonic()+120
        for i,process in enumerate(servers):
            while 'serving' not in (out/f'bank_server_{i}.log').read_text():
                if process.poll() is not None or time.monotonic()>deadline:
                    raise RuntimeError('Start-bank evaluator failed')
                time.sleep(.1)

        def worker(slot):
            player=Player(str(out/'bin/chushogi-az'),'',port=ports[slot%4])
            referee=Player(str(out/'bin/chushogi-gen'),'go random')
            rows=[]
            try:
                while True:
                    try: candidate=pending.get_nowait()
                    except queue.Empty: break
                    position='position sfen '+candidate['initial']+' moves '+' '.join(candidate['moves'])
                    referee.cmd(position,'ok')  # referee validates every prefix move
                    if referee.cmd('status','status')!='playing':
                        continue
                    sfen=referee.cmd('sfen','sfen')
                    player.cmd('seed '+str(protocol['bank_seed']),'ok')
                    player.cmd(position,'ok')
                    analysis=json.loads(player.cmd('analyze az --sims 1024 --batch 16 '
                        '--root-policy-temp 1.25 --mate-nodes 5000 --probe-depth 3 '
                        '--probe-nodes 2000 --proof-aware 1 --royal-filter 1','analysis'))
                    rows.append(dict(**candidate,sfen=sfen,score=analysis['root_score'],
                        accepted=acceptable(analysis),proven_mate=analysis['proven_mate'],
                        root_prior_occurrences=analysis['root_prior_occurrences']))
                    with progress_lock:
                        progress['evaluated']+=1
                        progress['accepted']+=int(rows[-1]['accepted'])
                        if progress['evaluated']%64==0 or progress['evaluated']==len(candidates):
                            save(out/'bank_progress.json',progress)
                return rows
            finally:
                player.close(); referee.close()

        with ThreadPoolExecutor(max_workers=44) as pool:
            rows=[r for batch in pool.map(worker,range(44)) for r in batch]
        rows.sort(key=lambda r:r['id'])
        save(out/'start_candidate_evaluations.json',rows)
        random.Random(protocol['bank_seed']).shuffle(rows)
        selected=[]; seen=set()
        for row in rows:
            key=' '.join(row['sfen'].split()[:3])
            if row['accepted'] and key not in seen:
                selected.append(row); seen.add(key)
                if len(selected)==protocol['bank_size']:
                    break
        if len(selected)<protocol['bank_size']:
            raise RuntimeError(f'Only {len(selected)} balanced unique starts; need {protocol["bank_size"]}')
        bank=out/'start_bank.json'
        save(bank,dict(positions=selected,checkpoint=protocol['checkpoint'],
            checkpoint_sha256=protocol['checkpoint_sha256'],score_window=[.4,.6],sims=1024,
            note='Model-estimated expected score, not a guarantee of equal winning chances.'))
        load_bank(bank)
        lengths=[len(r['moves']) for r in selected]
        summary=dict(candidates=len(candidates),searched=len(rows),accepted=sum(r['accepted'] for r in rows),
            selected=len(selected),source_games=len({r['source_game'] for r in selected}),
            min_ply=min(lengths),max_ply=max(lengths),mean_ply=sum(lengths)/len(lengths),
            black_to_move=sum(r['sfen'].split()[1]=='b' for r in selected),
            bank_sha256=sha256(bank))
        save(out/'start_bank_summary.json',summary)
        state['start_bank']=summary; save(out/'status.json',state)
        return bank
    finally:
        for process in servers:
            if process.poll() is None: process.terminate()
        for process in servers: process.wait(timeout=30)
        for log in logs: log.close()


def prepare_branches(source, iteration, out, binary, bank, iterations=20):
    shared=dict(root_policy_temp=1.25,strength_every=0,safe_sampling=True,safe_policy=True,
        start_bank=str(bank),start_bank_seed=20261118,start_bank_first_iteration=iteration+1)
    specs=[dict(name=name,start_probability=probability,**shared)
           for name,probability in (('standard',0.),('diversified',1.))]
    return prepare(source,iteration,out,binary,iterations,specs,44,2,4)


def validate_branch(run, first_iteration, iterations, diversified):
    games=positions=trainable=total_moves=prefix_plies=0
    endings=Counter(); unique=set(); start_ids=set()
    for iteration in range(first_iteration,first_iteration+iterations):
        paths=sorted((run/'games'/f'iter_{iteration:06d}').rglob('game_*.json'))
        if len(paths)!=88:
            raise RuntimeError('Incomplete training iteration')
        for path in paths:
            rec=json.loads(path.read_text());start=rec.get('start_ply',0)
            if (start>0)!=diversified or not rec['selfplay']['safe_sampling'] or not rec['selfplay']['safe_policy']:
                raise RuntimeError('Wrong start or safety settings')
            if len(rec['samples'])!=len(rec['moves'])-start or not rec['samples']:
                raise RuntimeError('Incomplete continuation samples')
            if diversified:
                prefix=(path.parent/'start_moves.txt').read_text().split()
                if rec['moves'][:start]!=prefix:
                    raise RuntimeError('Lost start history')
                identifier=history_id(rec['initial'],prefix)
                if identifier in start_ids: raise RuntimeError('A start was reused')
                start_ids.add(identifier)
            for i,sample in enumerate(rec['samples'],start):
                if sample['ply']!=i or abs(sample['progress']-i/1000)>1e-6:
                    raise RuntimeError('Incorrect absolute progress')
                unique.add(hashlib.sha256(base64.b64decode(sample['planes'])[:79*18]).digest())
                trainable+=i>=4
            games+=1;positions+=len(rec['samples']);prefix_plies+=start
            total_moves+=len(rec['moves']);endings[rec['reason']]+=1
    return dict(games=games,new_positions=positions,trainable_positions=trainable,
        unique_new_positions=len(unique),unique_position_fraction=len(unique)/positions,
        unique_starts=len(start_ids),mean_prefix_plies=prefix_plies/games,
        mean_continuation_plies=positions/games,mean_total_plies=total_moves/games,
        endings=dict(endings))


def evaluation_command(out, checkpoints, pairs, seed, name):
    return [sys.executable,str(out/'source/az/checkpoint_tournament.py'),'--checkpoints',*map(str,checkpoints),
        '--pairs',str(pairs),'--seed',str(seed),'--opening-plies','8','--sims','1024',
        '--mate-nodes','5000','--probe-depth','3','--probe-nodes','2000',
        '--proof-aware','--royal-filter','--workers','44','--eval-max-batch','128',
        '--eval-batch-wait-ms','1','--eval-tcp-nodelay','--az',str(out/'bin/chushogi-az'),
        '--gen',str(out/'bin/chushogi-gen'),'--out',str(out/name)]


def supervise(out):
    protocol=json.loads((out/'protocol.json').read_text())
    if (out/'status.json').exists(): raise RuntimeError('Already started; inspect status')
    state=dict(status='starting',pid=os.getpid(),started_at=time.time(),branches={})
    save(out/'status.json',state)
    process=None;active=None;training=False
    def stop(signum,frame): raise SystemExit(f'signal {signum}')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','CHUSHOGI_EVAL_POLICY':'legal'}
    try:
        if running_workloads(): raise RuntimeError('Another training/evaluation job is active')
        for path,digest in protocol['artifact_sha256'].items():
            if sha256(path)!=digest: raise RuntimeError(f'Frozen artifact changed: {path}')
        bank=build_bank(out,protocol,state)
        state['status']='preparing_identical_replay';save(out/'status.json',state)
        manifest=prepare_branches(Path(protocol['source']),protocol['iteration'],out/'branches',
            out/'bin/chushogi-az',bank,protocol['iterations'])
        order=['standard','diversified'];random.Random(protocol['order_seed']).shuffle(order)
        manifest.update(run_order=order,budget='Equal games and optimizer updates; not equal time or positions.')
        save(out/'manifest.json',manifest)
        import torch
        for name in order:
            if running_workloads(): raise RuntimeError('Competing job before training')
            if sha256(bank)!=state['start_bank']['bank_sha256']:
                raise RuntimeError('Frozen start bank changed')
            branch=next(b for b in manifest['branches'] if b['name']==name)
            active=Path(branch['run_dir'])
            info=dict(status='training',started_at=time.time())
            state.update(status='training',active_branch=name,run_order=order)
            state['branches'][name]=info;save(out/'status.json',state)
            training=True
            with (active/'console.log').open('w') as log:
                process=subprocess.Popen(branch['command'],stdout=log,stderr=subprocess.STDOUT,
                    env=env,start_new_session=True)
                info['pid']=process.pid;save(out/'status.json',state);code=process.wait()
            training=False;info['training_finished_at']=time.time()
            if code or (active/'STOP').exists(): raise RuntimeError(f'{name} failed/stopped')
            cp=active/'ckpt'/f'iter_{protocol["iteration"]+protocol["iterations"]:04d}.pt'
            checkpoint=torch.load(cp,map_location='cpu',weights_only=True)
            if checkpoint['step']!=protocol['end_step'] or checkpoint['optimizer'].get('kind')!='muon_adamw':
                raise RuntimeError('Checkpoint step or optimizer mismatch')
            if checkpoint['optimizer']['muon_updates']!=protocol['start_muon_updates']+200*protocol['iterations']:
                raise RuntimeError('Muon state did not continue')
            del checkpoint
            if not (active/'loop.log').read_text().rstrip().endswith('[loop] finished'):
                raise RuntimeError('Unclean training completion')
            metrics=validate_branch(active,protocol['iteration']+1,protocol['iterations'],name=='diversified')
            seconds=info['training_finished_at']-info['started_at']
            info.update(status='complete',checkpoint=str(cp),training_seconds=seconds,
                positions_per_second=metrics['new_positions']/seconds,**metrics)
            save(out/'status.json',state)
        state.pop('active_branch',None);active=None
        standard=Path(state['branches']['standard']['checkpoint'])
        diversified=Path(state['branches']['diversified']['checkpoint'])
        anchor=Path(manifest['branches'][0]['run_dir'])/'ckpt/anchor.pt'
        reports={}
        evaluations=[('primary_strength',[standard,diversified],protocol['pairs'],protocol['evaluation_seed']),
                     ('standard_vs_anchor',[anchor,standard],50,protocol['evaluation_seed']+300),
                     ('diversified_vs_anchor',[anchor,diversified],50,protocol['evaluation_seed']+400)]
        for name,checkpoints,pairs,seed in evaluations:
            if running_workloads(): raise RuntimeError('Competing job before evaluation')
            state.update(status='evaluating',active_evaluation=name);save(out/'status.json',state)
            command=evaluation_command(out,checkpoints,pairs,seed,name)
            save(out/f'{name}_command.json',command)
            with (out/f'{name}.log').open('w') as log:
                process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                state['evaluation_pid']=process.pid;save(out/'status.json',state)
                if process.wait(): raise RuntimeError('Tournament failed')
            rows=[json.loads(p.read_text()) for p in (out/name).glob('game_*.json')]
            openings={}
            for row in rows:
                opening=row['moves'][:8]
                if row['pair'] in openings and openings[row['pair']]!=opening:
                    raise RuntimeError('Unmatched openings')
                openings[row['pair']]=opening
            report=paired_report(rows,*checkpoints,pairs,seed)
            report.update(candidate=str(checkpoints[1]),opponent=str(checkpoints[0]))
            lo,hi=report['paired_bootstrap_95_interval']
            report['evidence']='candidate_favored' if lo>.5 else 'opponent_favored' if hi<.5 else 'inconclusive'
            save(out/name/'paired_analysis.json',report);reports[name]=report
        report=dict(strength=reports,training=state['branches'],start_bank=state['start_bank'],
            limits=['One training seed and frozen start bank.',
                    'Equal updates/games, unequal positions/time; this is not an equal-compute comparison.',
                    'Balance is a model estimate; expected score 0.5 can include drawish positions.',
                    'The inherited replay is identical; only newly generated games use the treatment.'])
        save(out/'report.json',report)
        state.update(status='complete',finished_at=time.time(),report=str(out/'report.json'))
        save(out/'status.json',state)
    except BaseException as error:
        if process is not None and process.poll() is None:
            if training:
                (active/'STOP').write_text('Finish current iteration\n');process.wait()
            else:
                os.killpg(process.pid,signal.SIGTERM);process.wait()
        state.update(status='failed',error=str(error),finished_at=time.time());save(out/'status.json',state)
        raise


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,default=ROOT/'az/data/safety_88600_to108600/main')
    ap.add_argument('--iteration',type=int,default=542)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--iterations',type=int,default=20)
    ap.add_argument('--bank-size',type=int,default=2048)
    ap.add_argument('--candidate-limit',type=int,default=6144)
    ap.add_argument('--bank-seed',type=int,default=202611180)
    ap.add_argument('--order-seed',type=int,default=20261118)
    ap.add_argument('--evaluation-seed',type=int,default=202613000)
    ap.add_argument('--pairs',type=int,default=200)
    ap.add_argument('--launch',action='store_true')
    ap.add_argument('--supervise',action='store_true',help=argparse.SUPPRESS)
    a=ap.parse_args();out=a.out.resolve()
    if a.supervise: supervise(out);return
    if a.iterations<=0 or a.bank_size<88*a.iterations or a.candidate_limit<a.bank_size or a.pairs<=0:
        ap.error('Positive counts and enough unique starts/candidates required')
    if running_workloads(): raise RuntimeError('Another training/evaluation job is active')
    source=a.source.resolve(strict=True);cp=source/'ckpt'/f'iter_{a.iteration:04d}.pt'
    cfg=json.loads((source/'loop_config.json').read_text())
    expected=dict(sims=1024,batch=16,train_steps=200,train_batch=256,max_positions=1000000,
        optimizer='muon_adamw',value_target='a0gb',lr_decay_steps=200000,lr=.001,
        safe_sampling=True,safe_policy=True,dynamic_games=True,temp_plies=-1,root_policy_temp=1.25)
    if any(cfg.get(k)!=v for k,v in expected.items()): raise ValueError('Unexpected source training settings')
    import torch
    checkpoint=torch.load(cp,map_location='cpu',weights_only=True)
    if checkpoint['optimizer'].get('kind')!='muon_adamw': raise ValueError('Hybrid state missing')
    start=int(checkpoint['step']);muon=int(checkpoint['optimizer']['muon_updates']);del checkpoint
    out.mkdir(parents=True,exist_ok=False);(out/'source/az').mkdir(parents=True)
    for path in (ROOT/'az').glob('*.py'): shutil.copy2(path,out/'source/az'/path.name)
    (out/'bin').mkdir()
    for name in ('chushogi-az','chushogi-gen'): shutil.copy2(ROOT/name,out/'bin'/name)
    artifacts={str(path):sha256(path) for path in (out/'source/az').glob('*.py')}
    artifacts.update({str(path):sha256(path) for path in (out/'bin').iterdir()})
    artifacts[str(cp)]=sha256(cp)
    protocol=dict(source=str(source),iteration=a.iteration,iterations=a.iterations,
        checkpoint=str(cp),checkpoint_sha256=sha256(cp),start_step=start,
        end_step=start+200*a.iterations,start_muon_updates=muon,python=sys.executable,
        bank_size=a.bank_size,candidate_limit=a.candidate_limit,bank_seed=a.bank_seed,
        order_seed=a.order_seed,evaluation_seed=a.evaluation_seed,pairs=a.pairs,
        artifact_sha256=artifacts,source_config=cfg)
    save(out/'protocol.json',protocol)
    if a.launch:
        launch_managed(out,[sys.executable,str(out/'source/az/diversification_experiment.py'),
                           '--out',str(out),'--supervise'],program='diversified-starts')
    else: print(f'Prepared frozen experiment: {out}',flush=True)


if __name__=='__main__': main()
