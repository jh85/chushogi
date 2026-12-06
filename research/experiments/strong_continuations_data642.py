"""Prepare searched training targets when the stronger rollout experiment selects search."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
from multiprocessing import get_context
from multiprocessing.util import Finalize
import fcntl
import os
import time

import numpy as np
import strong_continuations642 as study
import sibling_pilot642 as pilot
from common import manifest, save, sha

OUT,RUN=study.OUT,study.RUN
BUDGETS=(256,1024)
MIN_GAP=.01


def start_worker(queue):
    core=queue.get()
    os.sched_setaffinity(0,[core])
    os.chdir(study.prev.SNAP)
    directory=RUN/f'teacher-cpu{core:02d}'
    directory.mkdir(exist_ok=True)
    global ref,teacher
    stack=ExitStack()
    Finalize(None,stack.close,exitpriority=10)
    port=stack.enter_context(pilot.eval_server('teacher.pt',directory))
    teacher=stack.enter_context(closing(pilot.Player('./chushogi-az','',port=port)))
    ref=stack.enter_context(closing(pilot.Player('./chushogi-gen','')))
    ref.cmd('rules lishogi','ok')


def verify_position(row):
    ref.cmd('position sfen '+pilot.INITIAL,'ok')
    counts=Counter([pilot.board_key(pilot.INITIAL)])
    for ply,move in enumerate(row['moves'],1):
        ref.cmd('move '+move,'ok')
        sfen=ref.cmd('sfen','sfen')
        counts[pilot.board_key(sfen)]+=1
        if pilot.terminal(ref.cmd('status','status'),'sente',counts[pilot.board_key(sfen)],ply) is not None:
            raise ValueError('terminal prefix')
    if ref.cmd('sfen','sfen')!=row['sfen'] or len(row['moves'])!=row['ply']:
        raise ValueError('root mismatch')
    return counts


def exact_child(row,c,counts,side):
    pos,status=pilot.after(ref,row['sfen'],c['move'])
    if pos!=c['sfen']: raise ValueError('candidate board mismatch')
    key=pilot.board_key(pos)
    value=pilot.terminal(status,side,counts[key]+1,row['ply']+1)
    if value is not None: return dict(source='board_or_history',points=value,status=status),set()
    replies=set(ref.cmd('legal','legal').split())
    for reply in sorted(replies):
        after,status=pilot.after(ref,pos,reply)
        k=pilot.board_key(after)
        value=pilot.terminal(status,side,counts[k]+int(k==key)+1,row['ply']+2)
        if value==0: return dict(source='referee_one_ply_loss',points=0.,reply=reply,status=status),replies
    return None,replies


def grade(row):
    path=RUN/'scores'/(row['id']+'.json')
    if path.exists(): return
    counts=verify_position(row)
    side='sente' if row['ply']%2==0 else 'gote'
    children=[]
    start=time.monotonic()
    for child in row['children']:
        exact,replies=exact_child(row,child,counts,side)
        labels={}
        for b in BUDGETS:
            if exact is not None:
                labels[str(b)]=dict(exact,search=None)
                continue
            a=pilot.analysis(teacher,row['moves']+[child['move']],b)
            if a['best_move'] not in replies: raise ValueError('illegal teacher move')
            src='search'
            points=pilot.mover_points(a['root_score'])
            if a['proven_mate']: src,points='teacher_mate',0.
            elif a['all_root_moves_lost']: src,points='teacher_forced_loss',1.
            elif a['visits']!=b: raise ValueError('incomplete ordinary search')
            labels[str(b)]=dict(source=src,points=points,search={k:a[k] for k in (
                'root_score','root_value','root_wdl','visits','best_move','proven_mate',
                'all_root_moves_lost','selected_loss_plies','root_prior_occurrences','search_wall_seconds')})
        children.append(dict(move=child['move'],sfen=child['sfen'],labels=labels))
    save(path,dict(id=row['id'],children=children,worker_seconds=time.monotonic()-start))


def publish(rows,cfg):
    from train import features
    training=[]
    ranked=0
    audit_candidates=[]
    costs=0.
    counts=Counter()
    for row in rows:
        data=study.prev.load(RUN/'scores'/(row['id']+'.json'))
        if data['id']!=row['id']: raise ValueError('wrong search receipt')
        costs+=data['worker_seconds']
        ordinary=[]
        children=[]
        for idx,(c,old) in enumerate(zip(data['children'],row['children'],strict=True)):
            if (c['move'],c['sfen'])!=(old['move'],old['sfen']): raise ValueError('wrong search child')
            labels=c['labels']
            valid=all(labels[str(b)]['source']=='search' for b in BUDGETS)
            for b in BUDGETS:
                label=labels[str(b)]
                if label['source']=='search' and (label['search']['visits']!=b or
                    label['points']!=pilot.mover_points(label['search']['root_score'])):
                    raise ValueError('incorrect searched target')
            counts[labels['1024']['source']]+=1
            ordinary.append(valid)
            children.append(dict(c,nominator=('nnue','az')[idx],use_value=valid,
                                 value_target=labels['1024']['points'] if valid else None))
        gaps=[children[1]['labels'][str(b)]['points']-children[0]['labels'][str(b)]['points'] for b in BUDGETS]
        allowed=all(ordinary) and gaps[0]*gaps[1]>0 and min(map(abs,gaps))>=MIN_GAP
        selected=int(gaps[1]>0) if allowed else None
        ranked+=int(allowed)
        if all(ordinary):
            audit_candidates.append((abs(gaps[1]),row['seed'],row['window'],row['id'],gaps,row['strong'],
                                     [[x for x in c['strong']] for c in row['children']],allowed))
        training.append(dict(id=row['id'],split='train',seed=row['seed'],window=row['window'],ply=row['ply'],
                    moves=row['moves'],sfen=row['sfen'],children=children,rank_preferred_child=selected))
    if len(training)!=48 or len({r['seed'] for r in training})!=24: raise ValueError('training split changed')
    study.archive(OUT/'training-data.json.gz',training)
    # Layout consumed by the signed-width trainer. Column 0 controls the sibling
    # ranking weight. Equal column-0 targets switch off ranking while keeping value supervision.
    encoded=[[features(c['sfen']) for c in row['children']] for row in training]
    x=np.zeros((len(training),3,max(len(f) for root in encoded for f in root)),dtype=np.int64)
    y=np.zeros((len(training),3,2),dtype=np.float32)
    mask=np.zeros((len(training),3),dtype=bool)
    for i,row in enumerate(training):
        for j,(c,f) in enumerate(zip(row['children'],encoded[i],strict=True)):
            x[i,j,:len(f)]=f
            mask[i,j]=c['use_value']
            if mask[i,j]:
                y[i,j,1]=c['value_target']
                if row['rank_preferred_child'] is not None: y[i,j,0]=c['labels']['256']['points']
    temp=OUT/'pending-tensors.npz'
    np.savez_compressed(temp,ids=x,targets=y,mask=mask,root_ids=[r['id'] for r in training])
    tensors=OUT/'training-tensors.npz'
    temp.replace(tensors)
    audits=[]
    for _,_,_,key,gaps,strong,outcomes,rank_ok in sorted(audit_candidates,key=lambda e:(-e[0],e[1],e[2]))[:6]:
        gaps_play=np.subtract(outcomes[1],outcomes[0])
        direction=np.sign(gaps[1])
        comparison=(gaps_play*direction)
        if direction==0: verdict='teacher_tied'
        elif (comparison>0).all(): verdict='both_agree'
        elif (comparison<0).all(): verdict='both_disagree'
        elif (comparison==0).all(): verdict='both_tie'
        elif (comparison>=0).all(): verdict='one_agrees_one_ties'
        elif (comparison<=0).all(): verdict='one_disagrees_one_ties'
        else: verdict='conflicting_assignments'
        audits.append(dict(id=key,search_gaps=gaps,assignment_score_gaps=gaps_play.tolist(),verdict=verdict,
                           strong_preference=strong,rank_eligible=rank_ok))
    report=dict(decision=sha(OUT/'decision.json'),protocol=sha(OUT/'search/config.json'),
                training=sha(OUT/'training-data.json.gz'),tensors=sha(tensors),
                training_roots=len(rows),training_games=len({r['seed'] for r in rows}),
                ordinary_value_targets=int(mask.sum()),ranking_pairs=ranked,deep_sources=dict(counts),
                largest_gap_audit=audits,summed_worker_hours=costs/3600,
                teacher_sha=cfg['files']['teacher.pt'])
    save(OUT/'data-selection.json',report)
    print('Selected',int(mask.sum()),'ordinary value targets and',ranked,'ranking pairs.',flush=True)


def run():
    decision=study.prev.load(OUT/'decision.json')
    cfg=study.prev.load(OUT/'config.json')
    if decision['selected']!='search': raise ValueError('experiment selected rollout training')
    if decision['protocol']!=sha(OUT/'config.json') or decision['positions']!=sha(OUT/'positions.json.gz'):
        raise ValueError('changed rollout results')
    for name,h in cfg['files'].items():
        if sha(study.prev.SNAP/name)!=h: raise ValueError('changed engine or teacher')
    rows=study.read_archive(OUT/'positions.json.gz')
    manifest(OUT/'search',dict(driver=sha(__file__),teacher_command=pilot.TEACHER_SEARCH,seed=642,
        budgets=list(BUDGETS),min_gap=MIN_GAP,teacher=cfg['files']['teacher.pt'],teacher_driver=sha(pilot.__file__),
        protocol=decision['protocol'],decision=sha(OUT/'decision.json'),population=cfg['keys']))
    if [r['id'] for r in rows]!=cfg['keys']: raise ValueError('wrong search population')
    (RUN/'scores').mkdir(exist_ok=True)
    pending=[r for r in rows if not (RUN/'scores'/(r['id']+'.json')).exists()]
    if pending:
        ctx=get_context('spawn')
        queue=ctx.Queue()
        for core in study.CORES: queue.put(core)
        with ProcessPoolExecutor(len(study.CORES),mp_context=ctx,initializer=start_worker,initargs=(queue,)) as workers:
            for _ in workers.map(grade,pending): pass
    publish(rows,cfg)


if __name__=='__main__':
    with (RUN/'selection.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
