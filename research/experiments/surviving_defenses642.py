"""Freeze and grade two distinct immediately viable defenses for each lion encounter."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
import fcntl
import hashlib
import os
import random
import sys
import time

import lion_encounters642 as prev
from common import manifest, revision, save, sha

ROOT, pilot, task = prev.ROOT, prev.pilot, prev.task
RUN = ROOT/'research/runs/surviving-defenses642'
OUT = ROOT/'research/results/surviving-defenses642'
TRAJ = RUN/'trajectories'
FIRST, GUIDED, SPLIT, BOOT = 1354200,1364200,1374200,1384200
CPUS = tuple(range(4,16))
BUDGETS = (64,256,1024)
QUOTAS = {'natural_train':128,'natural_test':96,'guided_test':32}


def pool(ref):
    histories, lines = {}, []
    for seed in range(FIRST,FIRST+2048):
        g = pilot.load(TRAJ/'games'/f'{seed}.json')
        if g['seed']!=seed or sha(TRAJ/f'{seed}.tsv')!=g['data_sha256']:
            raise ValueError('source game checksum mismatch')
        histories[seed] = g['moves']
        lines.append('\t'.join([str(seed),g['status'],' '.join(g['moves'])]))
    natural = prev.run_scanner('scan',lines)
    digest = hashlib.sha256(('\n'.join(lines)+'\n').encode()).hexdigest()
    openings = []
    for seed in range(GUIDED,GUIDED+96):
        moves,_ = pilot.opening(ref,10,seed)
        openings.append(str(seed)+' '+' '.join(moves))
    guided = prev.run_scanner('guide',openings)
    records = defaultdict(list)
    coverage = {}
    for source, scanned in [('natural',natural),('guided',guided)]:
        entries = [line.split('\t') for line in scanned]
        replies = prev.run_scanner('defenses',[e[7]+'\t'+prev.SQUARE.findall(e[2])[-1] for e in entries])
        eligible_seeds = set()
        unique_roots = 0
        for entry,reply in zip(entries,replies,strict=True):
            seed,ply,move,d1,d2,royals,before,root,*suffix = entry
            seed,ply = int(seed),int(ply)
            if suffix: histories[seed] = suffix[0].split()
            if histories[seed][ply]!=move: raise ValueError('wrong played approach')
            # Distinct lion two-step paths can result in exactly the same continuation.
            boards = {}
            for t in sorted(reply.split()):
                kind,m = t.split(':')
                child,status = pilot.after(ref,root,m)
                if status!='playing': raise ValueError('defense ended on the board')
                boards.setdefault(pilot.board_key(child),dict(move=m,sfen=child,action=kind))
            if len(boards)<2: continue
            unique_roots += 1
            eligible_seeds.add(seed)
            records[seed].append(dict(seed=seed,source=source,ply=ply+1,approach=move,from_distance=int(d1),
                 to_distance=int(d2),royals=int(royals),before=before,sfen=root,defenses=list(boards.values())))
        coverage[source]=dict(scanned_approaches=len(entries),approach_games=len({e[0] for e in entries}),
                              two_distinct_board_safe_replies=unique_roots,games=len(eligible_seeds))
    return histories,records,dict(coverage=coverage,natural_trajectories_sha256=digest)


def replay(ref,moves):
    ref.cmd('position sfen '+pilot.INITIAL,'ok')
    history = Counter([pilot.board_key(pilot.INITIAL)])
    opening = None
    for ply,m in enumerate(moves,1):
        ref.cmd('move '+m,'ok')
        sfen = ref.cmd('sfen','sfen')
        history[pilot.board_key(sfen)] += 1
        if ply==10: opening = task.input_key(sfen)
    if max(history.values())>=4 or len(moves)>=1000 or ref.cmd('status','status')!='playing':
        raise ValueError('terminal source root')
    return sfen,history,opening


def verify_defense(ref,row,c,history):
    sfen,status = pilot.after(ref,row['sfen'],c['move'])
    if sfen!=c['sfen'] or status!='playing' or history[pilot.board_key(sfen)]>=3 or row['ply']+1>=1000:
        raise ValueError('illegal, terminal or repeated child')
    lion = prev.SQUARE.findall(row['approach'])[-1]
    before,after_board = prev.board(row['sfen']),prev.board(sfen)
    piece = before[lion]
    if piece.lower() not in ('n','+o'): raise ValueError('missing approaching lion')
    if c['action']=='capture':
        if after_board.get(lion)==piece: raise ValueError('approaching lion survived its capture')
    elif c['action']=='escape':
        squares = prev.SQUARE.findall(c['move'])
        royal = before[squares[0]]
        enemy_lions = [sq for sq,p in after_board.items() if p.isupper()==piece.isupper() and p.lower() in ('n','+o')]
        if (royal.lower() not in ('k','+e') or royal.isupper()==piece.isupper() or
            prev.distance(squares[0],lion)>2 or after_board[squares[-1]]!=royal or
            any(prev.distance(squares[-1],sq)<=2 for sq in enemy_lions)):
            raise ValueError('royal did not escape the lions')
    else: raise ValueError('unknown defense')
    attacker = 'gote' if row['sfen'].split()[1]=='b' else 'sente'
    legal = set(ref.cmd('legal','legal').split())
    for m in legal:
        after,status = pilot.after(ref,sfen,m)
        k = pilot.board_key(after)
        repeats = history[k] + int(k==pilot.board_key(sfen)) + 1
        if pilot.terminal(status,attacker,repeats,row['ply']+2)==1:
            raise ValueError('immediate win against sampled defense')
    return legal


def prepare():
    cfg = pilot.load(prev.OUT/'config.json')
    gen = pilot.load(TRAJ/'config.json')
    if gen!=dict(cfg['generator'],games=2048,seed=FIRST) or sha(prev.CHECKPOINT)!=cfg['teacher']:
        raise ValueError('source games or teacher differ from protocol')
    if (sha(prev.SCANNER)!=cfg['scanner'] or sha(prev.__file__)!=cfg['driver'] or
        any(sha(ROOT/k)!=v for k,v in cfg['label_files'].items()) or sha(pilot.NET)!=cfg['nomination_model']):
        raise ValueError('dependency differs from the prior study')
    manifest(OUT,dict(revision=revision(),driver=sha(__file__),previous=sha(prev.OUT/'config.json'),
        previous_plan=sha(prev.OUT/'plan.json.gz'),teacher=cfg['teacher'],generator=gen,teacher_seed=642,
        search=pilot.TEACHER_SEARCH,cpus=list(CPUS),threads=1,gpu='none',hardware='AMD Ryzen 9 9955HX',
        rules='lishogi',repeat=4,ply_cap=1000,guided=[GUIDED,GUIDED+95],split_seed=SPLIT,
        new_game_counts=QUOTAS,selection='uniform pair without replacement from distinct continuing defense boards',
        budgets=list(BUDGETS),spot_check='4096 simulations on first 16 frozen natural holdout games',
        bootstrap_resamples=10000,bootstrap_seed=BOOT,training_seeds=[1234200,1234201,1234202],
        primary='natural 2-child-ply agreement: signed-16 trained with added 1024 labels minus prior encounter signed-16',
        primary_population='both children ordinary at 256 and 1024, gap >= .01 at 256 and unequal at 1024; retain reversals',
        comparisons='same data with 256 labels, distance input, static and depth-3 diagnostics, separate guided transfer'))
    if (OUT/'selection.json').exists():
        if sha(OUT/'plan.json.gz')!=pilot.load(OUT/'selection.json')['plan']: raise ValueError('changed plan')
        return task.read_archive(OUT/'plan.json.gz')
    with ExitStack() as stack:
        ref = stack.enter_context(closing(pilot.Player('./chushogi-gen','')))
        ref.cmd('rules lishogi','ok')
        material = pilot.ab_player(stack,str(pilot.NET))
        used = prev.protected(ref)
        prev_plan = task.read_archive(prev.OUT/'plan.json.gz')
        for r in prev_plan:
            used.update(task.input_key(c['sfen']) for c in [r,*r['children']])
            used.update(task.input_key(r[k]) for k in ('before','after'))
            ref.cmd('position sfen '+pilot.INITIAL+' moves '+' '.join(r['moves'][:10]),'ok')
            used.add(task.input_key(ref.cmd('sfen','sfen')))
        histories,records,info = pool(ref)
        rng = random.Random(SPLIT)
        seeds = list(range(FIRST,FIRST+2048))
        rng.shuffle(seeds)
        cut = len(seeds)*3//5
        guided = list(range(GUIDED,GUIDED+96))
        rng.shuffle(guided)
        plan = []
        for group, candidates in [('natural_train',seeds[:cut]),('natural_test',seeds[cut:]),('guided_test',guided)]:
            count = 0
            for seed in candidates:
                if count==QUOTAS[group]: break
                events = list(records[seed])
                rng.shuffle(events)
                for event in events:
                    moves = histories[seed][:event['ply']]
                    root,history,opening = replay(ref,moves)
                    if root!=event['sfen']: raise ValueError('bad root history')
                    common = {opening,task.input_key(root),task.input_key(event['before'])}
                    if common & used or event['ply']+1>=1000: continue
                    choices = [c for c in event['defenses'] if history[pilot.board_key(c['sfen'])]<3
                               and task.input_key(c['sfen']) not in used]
                    if len(choices)<2: continue
                    children = rng.sample(choices,2)
                    # Keep the full candidate count to distinguish two choices from two sampled choices.
                    row = {k:v for k,v in event.items() if k!='defenses'}
                    row.update(id=len(plan),moves=moves,split=group.split('_')[-1],candidates=len(choices),children=children)
                    row['spot_check'] = group=='natural_test' and count<16
                    for c in children:
                        c['incumbent_static_cp'] = -pilot.static(material,c['sfen'])
                        c['terminal_points'] = None
                    used.update(common | {task.input_key(c['sfen']) for c in children})
                    plan.append(row)
                    count+=1
                    break
            if count!=QUOTAS[group]: raise ValueError(f'{group} obtained only {count} games')
    pilot.archive(OUT/'plan.json.gz',plan)
    save(OUT/'selection.json',dict(**info,plan=sha(OUT/'plan.json.gz')))
    return plan


def worker(job):
    cpu,rows = job
    os.sched_setaffinity(0,[cpu])
    lane = RUN/f'cpu{cpu}'
    lane.mkdir(exist_ok=True)
    with ExitStack() as stack:
        port = stack.enter_context(pilot.eval_server(str(prev.CHECKPOINT),lane))
        az = stack.enter_context(closing(pilot.Player('./chushogi-az','',port=port)))
        ref = stack.enter_context(closing(pilot.Player('./chushogi-gen','')))
        ref.cmd('rules lishogi','ok')
        for row in rows:
            path = RUN/'labels'/f"{row['id']:03d}.json"
            if path.exists(): continue
            root,history,_ = replay(ref,row['moves'])
            if root!=row['sfen']: raise ValueError('wrong root')
            for c in row['children']:
                legal = verify_defense(ref,row,c,history)
                c['verified_countermoves'] = len(legal)
                labels = {}
                for budget in (*BUDGETS,4096) if row['spot_check'] else BUDGETS:
                    a = pilot.analysis(az,row['moves']+[c['move']],budget)
                    if a['best_move'] not in legal: raise ValueError('illegal teacher reply')
                    if not a['proven_mate'] and not a['all_root_moves_lost'] and a['visits']!=budget:
                        raise ValueError('wrong ordinary search budget')
                    labels[str(budget)] = dict(points=pilot.mover_points(a['root_score']),
                         source='teacher_mate' if a['proven_mate'] else 'search',
                         search={k:a[k] for k in ('best_move','root_score','root_value','root_wdl','visits',
                                                   'proven_mate','all_root_moves_lost','selected_loss_plies',
                                                   'root_prior_occurrences','search_wall_seconds')})
                c['labels']=labels
            save(path,row)


def run():
    os.chdir(ROOT)
    (RUN/'labels').mkdir(parents=True,exist_ok=True)
    if sys.argv[1:]==['--status']:
        print(f"{len(list((RUN/'labels').glob('*.json')))}/{sum(QUOTAS.values())} roots labeled")
        return
    with (RUN/'label.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan = prepare()
        if sys.argv[1:]==['--prepare']: return
        if sys.argv[1:]: raise ValueError('unexpected argument')
        if (OUT/'label-summary.json').exists():
            if sha(OUT/'labels.json.gz')!=pilot.load(OUT/'label-summary.json')['labels']: raise ValueError('changed labels')
            return
        print('Frozen',len(plan),'games. Labeling two defenses per game.',flush=True)
        start = time.monotonic()
        with ProcessPoolExecutor(len(CPUS)) as executor:
            list(executor.map(worker,[(cpu,plan[i::len(CPUS)]) for i,cpu in enumerate(CPUS)]))
        rows = [pilot.load(RUN/'labels'/f"{r['id']:03d}.json") for r in plan]
        for r,p in zip(rows,plan,strict=True):
            if any(r[k]!=p[k] for k in p if k!='children'): raise ValueError('root differs from plan')
            for c,planned in zip(r['children'],p['children'],strict=True):
                expected = (*BUDGETS,4096) if r['spot_check'] else BUDGETS
                if any(c[k]!=v for k,v in planned.items()) or set(c['labels'])!=set(map(str,expected)):
                    raise ValueError('child differs from plan')
                for label in c['labels'].values():
                    if abs(1-label['points']-label['search']['root_score'])>1e-8:
                        raise ValueError('wrong perspective')
        pilot.archive(OUT/'labels.json.gz',rows)
        save(OUT/'label-summary.json',dict(labels=sha(OUT/'labels.json.gz'),plan=sha(OUT/'plan.json.gz'),
            elapsed_seconds=time.monotonic()-start,countermoves_checked=sum(c['verified_countermoves'] for r in rows for c in r['children'])))
        print('Verified all labels',flush=True)


if __name__=='__main__':
    run()
