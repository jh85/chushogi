"""Select fresh defense pairs and run the frozen screening and holdout protocol."""
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack, closing
import fcntl
import hashlib
import multiprocessing as mp
from multiprocessing.util import Finalize
import os
import random
import sys
import time

import screened_defense_design642 as design
import surviving_defenses642 as old
from common import manifest, revision, save, sha

OUT, RUN, ROOT = design.OUT, design.RUN, design.ROOT
pilot, task, prev = old.pilot, old.task, old.prev
TRAJ = RUN/'trajectories'
FIELDS = ('best_move','root_score','root_value','root_wdl','visits','proven_mate',
          'all_root_moves_lost','selected_loss_plies','root_prior_occurrences','search_wall_seconds')


def passed(row, budget):
    a,b = [c['labels'][str(budget)] for c in row['children']]
    return a['source']==b['source']=='search' and abs(a['points']-b['points']) >= .01


def pool(ref):
    histories, lines = {}, []
    for seed in range(design.FIRST,design.FIRST+design.GAMES):
        g = pilot.load(TRAJ/'games'/f'{seed}.json')
        if seed!=g['seed'] or sha(TRAJ/f'{seed}.tsv')!=g['data_sha256']:
            raise ValueError('game receipt mismatch')
        lines.append('\t'.join((str(seed),g['status'],' '.join(g['moves']))))
        histories[seed]=g['moves']
    entries=[s.split('\t') for s in prev.run_scanner('scan',lines)]
    replies=prev.run_scanner('defenses',[e[7]+'\t'+prev.SQUARE.findall(e[2])[-1] for e in entries])
    records=defaultdict(list)
    for e,reply in zip(entries,replies,strict=True):
        seed,ply,move,d1,d2,royals,before,root=e
        seed,ply=int(seed),int(ply)
        if histories[seed][ply]!=move: raise ValueError('approach differs from game')
        if len(reply.split())<2: continue
        boards={}
        for token in sorted(reply.split()):
            kind,m=token.split(':')
            child,status=pilot.after(ref,root,m)
            if status!='playing': raise ValueError('terminal candidate')
            boards.setdefault(pilot.board_key(child),dict(move=m,sfen=child,action=kind))
        if len(boards)>=2:
            records[seed].append(dict(seed=seed,source='natural',ply=ply+1,approach=move,
                 from_distance=int(d1),to_distance=int(d2),royals=int(royals),before=before,
                 sfen=root,defenses=list(boards.values())))
    digest=hashlib.sha256(('\n'.join(lines)+'\n').encode()).hexdigest()
    return histories,records,dict(approaches=len(entries),source_game_digest=digest,
               games_with_approach=len({e[0] for e in entries}),games_with_two_defenses=len(records))


def prepare():
    order=design.freeze()
    cfg=pilot.load(prev.OUT/'config.json')
    if (pilot.load(TRAJ/'config.json')!=dict(cfg['generator'],games=design.GAMES,seed=design.FIRST)
        or sha(prev.CHECKPOINT)!=cfg['teacher'] or sha(prev.SCANNER)!=cfg['scanner']
        or any(sha(ROOT/k)!=v for k,v in cfg['label_files'].items()) or sha(pilot.NET)!=cfg['nomination_model']):
        raise ValueError('generator, engine, referee, teacher or model differs from specifications')
    manifest(OUT/'provenance',dict(protocol=sha(OUT/'config.json'),revision=revision(),driver=sha(__file__),
        design=sha(design.__file__),prior_driver=sha(old.__file__),scanner=sha(prev.SCANNER),
        teacher=cfg['teacher'],command=pilot.TEACHER_SEARCH,teacher_seed=642,generator=pilot.load(TRAJ/'config.json'),
        label_files=cfg['label_files'],nomination_model=sha(pilot.NET),
        prior_plans=[sha(x.OUT/'plan.json.gz') for x in (prev,old)],hardware='AMD Ryzen 9 9955HX'))
    if (OUT/'selection.json').exists():
        if sha(OUT/'plan.json.gz')!=pilot.load(OUT/'selection.json')['plan']: raise ValueError('changed plan')
        return task.read_archive(OUT/'plan.json.gz')
    with ExitStack() as stack:
        ref=stack.enter_context(closing(pilot.Player('./chushogi-gen','')))
        ref.cmd('rules lishogi','ok')
        material=pilot.ab_player(stack,str(pilot.NET))
        used=prev.protected(ref)
        for directory in (prev.OUT,old.OUT):
            for r in task.read_archive(directory/'plan.json.gz'):
                used.update(task.input_key(c['sfen']) for c in [r,*r['children']])
                used.update(task.input_key(r[k]) for k in ('after','before') if k in r)
                ref.cmd('position sfen '+pilot.INITIAL+' moves '+' '.join(r['moves'][:10]),'ok')
                used.add(task.input_key(ref.cmd('sfen','sfen')))
        histories,records,info=pool(ref)
        plan=[]
        for index,seed in enumerate(order):
            rng=random.Random(design.PAIRS+seed)
            events=records.get(seed,[])[:]
            rng.shuffle(events)
            for event in events:
                moves=histories[seed][:event['ply']]
                root,history,opening=old.replay(ref,moves)
                if root!=event['sfen']: raise ValueError('replay differs from scanner')
                group={opening,task.input_key(root),task.input_key(event['before'])}
                if group & used or event['ply']+1>=1000: continue
                choices=[c for c in event['defenses'] if history[pilot.board_key(c['sfen'])]<3
                         and task.input_key(c['sfen']) not in used]
                if len(choices)<2: continue
                children=rng.sample(choices,2)
                row={k:v for k,v in event.items() if k!='defenses'}
                row.update(id=seed,moves=moves,candidates=len(choices),children=children,
                           split='test' if index<design.HOLDOUT else 'train')
                for c in children:
                    c.update(terminal_points=None,incumbent_static_cp=-pilot.static(material,c['sfen']))
                used.update(group | {task.input_key(c['sfen']) for c in children})
                plan.append(row)
                break
    pilot.archive(OUT/'plan.json.gz',plan)
    save(OUT/'selection.json',dict(**info,plan=sha(OUT/'plan.json.gz'),pairs=dict(Counter(r['split'] for r in plan))))
    return plan


def initialize(queue):
    global ref, az
    cpu=queue.get()
    os.sched_setaffinity(0,[cpu])
    lane=RUN/f'cpu{cpu}'
    lane.mkdir(exist_ok=True)
    stack=ExitStack()
    Finalize(None,stack.close,exitpriority=10)
    port=stack.enter_context(pilot.eval_server(str(prev.CHECKPOINT),lane))
    az=stack.enter_context(closing(pilot.Player('./chushogi-az','',port=port)))
    ref=stack.enter_context(closing(pilot.Player('./chushogi-gen','')))
    ref.cmd('rules lishogi','ok')


def receipt(row):
    return RUN/'labels'/f"{row['id']}.json"


def grade(row,budgets):
    path=receipt(row)
    if path.exists():
        saved=pilot.load(path)
        if any(saved[k]!=v for k,v in row.items() if k!='children') or any(
            any(c[k]!=v for k,v in planned.items()) for c,planned in zip(saved['children'],row['children'],strict=True)):
            raise ValueError('receipt differs from frozen plan')
        row=saved
    if all(str(b) in c.get('labels',{}) for c in row['children'] for b in budgets): return passed(row,256)
    started=time.monotonic()
    sfen,history,_=old.replay(ref,row['moves'])
    if sfen!=row['sfen']: raise ValueError('root mismatch')
    for c in row['children']:
        legal=old.verify_defense(ref,row,c,history)
        c['verified_countermoves']=len(legal)
        labels=c.setdefault('labels',{})
        for b in budgets:
            if str(b) in labels: continue
            a=pilot.analysis(az,[*row['moves'],c['move']],b)
            if a['best_move'] not in legal: raise ValueError('illegal teacher reply')
            raw=pilot.mover_points(a['root_score'])
            source='search'
            points=raw
            if a['proven_mate']:
                source,points='teacher_mate',0.
            elif a['all_root_moves_lost']:
                source,points='teacher_forced_loss',1.
            elif a['visits']!=b: raise ValueError('ordinary search budget mismatch')
            labels[str(b)]=dict(source=source,points=points,raw_points=raw,search={k:a[k] for k in FIELDS})
    row['worker_seconds']=row.get('worker_seconds',0.)+time.monotonic()-started
    save(path,row)
    return passed(row,256)


def run():
    os.chdir(ROOT)
    (RUN/'labels').mkdir(parents=True,exist_ok=True)
    if sys.argv[1:]==['--status']:
        counts=Counter()
        for p in (RUN/'labels').glob('*.json'):
            r=pilot.load(p)
            counts[(r['split'],'screened' if '1024' not in r['children'][0]['labels'] else 'deep')]+=1
            if r['split']=='train' and passed(r,256): counts[('train','passed')]+=1
        print(dict(counts))
        return
    plan=prepare()
    if sys.argv[1:]==['--prepare']: return
    if sys.argv[1:]: raise ValueError('unexpected arguments')
    if (OUT/'label-summary.json').exists():
        for k in ('labels','screen'):
            if sha(OUT/(k+'.json.gz'))!=pilot.load(OUT/'label-summary.json')[k]: raise ValueError('changed archive')
        return
    train=[r for r in plan if r['split']=='train']
    held=[r for r in plan if r['split']=='test']
    print(f'{len(train)} training candidates, {len(held)} reserved pairs',flush=True)
    start=time.monotonic()
    ctx=mp.get_context('fork')
    queue=ctx.Queue()
    for cpu in design.CPUS: queue.put(cpu)
    with ProcessPoolExecutor(len(design.CPUS),mp_context=ctx,initializer=initialize,initargs=(queue,)) as executor:
        accepted=set()
        submitted=0
        pending={}
        while len(accepted)<design.TARGET:
            limit=min(len(design.CPUS),design.TARGET-len(accepted))
            while len(pending)<limit and submitted<len(train):
                r=train[submitted]
                submitted+=1
                pending[executor.submit(grade,r,(256,))]=r['id']
            if not pending: raise ValueError('screen exhausted the frozen pool')
            for future in wait(pending,return_when=FIRST_COMPLETED).done:
                key=pending.pop(future)
                if future.result(): accepted.add(key)
        if pending: raise ValueError('screen exceeded its stopping rule')
        screen=[pilot.load(receipt(r)) for r in train[:submitted]]
        # Store only the screening search here, including on resume after a partial deep run.
        for r in screen:
            r.pop('worker_seconds')
            for c in r['children']: c['labels']={'256':c['labels']['256']}
        pilot.archive(OUT/'screen.json.gz',screen)
        extra=[r for r in train[:submitted] if r['id'] in accepted]
        print(f'Screen accepted {len(extra)} of {submitted}. Grading both moves on {len(extra)+len(held)} games.',flush=True)
        jobs=[executor.submit(grade,r,(64,1024) if r['split']=='train' else (256,1024)) for r in extra+held]
        for future in jobs: future.result()
    queue.close()
    rows=[pilot.load(receipt(r)) for r in extra+held]
    for r in rows:
        expected={'256','1024'} | ({'64'} if r['split']=='train' else set())
        if any(set(c['labels'])!=expected for c in r['children']): raise ValueError('missing labels')
    pilot.archive(OUT/'labels.json.gz',rows)
    save(OUT/'label-summary.json',dict(labels=sha(OUT/'labels.json.gz'),screen=sha(OUT/'screen.json.gz'),
        plan=sha(OUT/'plan.json.gz'),screened=submitted,accepted=len(extra),reserved_pairs=len(held),
        elapsed_this_invocation_seconds=time.monotonic()-start,
        worker_seconds=sum(pilot.load(receipt(r))['worker_seconds'] for r in train[:submitted]+held)))
    print('Deep labels complete',flush=True)


if __name__=='__main__':
    RUN.mkdir(exist_ok=True,parents=True)
    with (RUN/'label.lock').open('a') as lock:
        if '--status' not in sys.argv: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
