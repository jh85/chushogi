"""Freeze and label played lion approaches with legal defenses and a separate two-royal sample."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, closing
import fcntl
from itertools import combinations
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

import sibling_train642 as task
from common import manifest, revision, save, sha

pilot, ROOT = task.pilot, task.ROOT
RUN = ROOT / 'research/runs/lion-encounters642'
OUT = ROOT / 'research/results/lion-encounters642'
SOURCE = RUN / 'trajectories'
SCANNER = RUN / 'lion-encounters'
CHECKPOINT = task.CHECKPOINT
FIRST, GUIDED, SPLIT, BOOT = 1314200, 1324200, 1334200, 1344200
CPUS = tuple(range(4, 16))
QUOTAS = {'natural': {'train':96, 'test':64}, 'guided': {'train':32, 'test':32}}
SQUARE = re.compile(r'\d+[a-l]')
TOKEN = re.compile(r'\d+|\+?[a-zA-Z]')
SEP = '\t'


def board(sfen):
    pieces = {}
    for y, rank in enumerate(sfen.split()[0].split('/')):
        x = 12
        for tok in TOKEN.findall(rank):
            if tok.isdigit():
                x -= int(tok)
            else:
                pieces[f'{x}{chr(97+y)}'] = tok
                x -= 1
        assert x == 0
    return pieces


def distance(a, b):
    return max(abs(int(a[:-1])-int(b[:-1])), abs(ord(a[-1])-ord(b[-1])))


def run_scanner(mode, lines):
    out = subprocess.run([SCANNER, mode], input='\n'.join(lines)+'\n', text=True,
                         capture_output=True)
    if out.returncode:
        raise RuntimeError(out.stderr)
    return out.stdout.splitlines()


def protected(ref):
    blocked = {task.input_key(s+' 1') for s in pilot.protected_boards(ref)}
    for directory in [task.OUT, pilot.OUT]:
        for r in task.read_archive(directory/'labels.json.gz'):
            blocked.update(task.input_key(c['sfen']) for c in [r, *r['children']])
        for g in task.read_archive(directory/'trajectories.json.gz').values():
            ref.cmd('position sfen '+pilot.INITIAL+' moves '+' '.join(g['moves'][:10]), 'ok')
            blocked.add(task.input_key(ref.cmd('sfen','sfen')))
    for path in sorted((ROOT/'research/results').rglob('config.json')):
        cfg = pilot.load(path)
        for o in cfg.get('openings', []) if isinstance(cfg.get('openings'),list) else []:
            if isinstance(o,dict) and 'sfen' in o:
                blocked.add(task.input_key(o['sfen']))
    for phase, n in [('train-games',432),('test-games',48)]:
        files = sorted((ROOT/'research/runs/distill642'/phase).glob('*.tsv'))
        if len(files)!=n:
            raise ValueError('incomplete distillation corpus')
        for f in files:
            blocked.update(task.input_key(row.split('\t')[0]) for row in f.read_text().splitlines())
    return blocked


def sources(ref):
    lines, histories = [], {}
    for seed in range(FIRST,FIRST+1024):
        g = pilot.load(SOURCE/'games'/f'{seed}.json')
        if g['seed']!=seed or sha(SOURCE/f'{seed}.tsv')!=g['data_sha256']:
            raise ValueError('source trajectory checksum mismatch')
        lines.append(SEP.join((str(seed),g['status'],' '.join(g['moves']))))
        histories[seed] = g['moves']
    natural = run_scanner('scan',lines)
    openings = []
    for seed in range(GUIDED,GUIDED+256):
        prefix,_ = pilot.opening(ref,10,seed)
        openings.append(str(seed)+' '+' '.join(prefix))
    guided = run_scanner('guide',openings)
    records = defaultdict(list)
    for source,rows in [('natural',natural),('guided',guided)]:
        for line in rows:
            seed,ply,move,d1,d2,royals,before,after,*suffix = line.split(SEP)
            seed,ply = int(seed),int(ply)
            if suffix:
                histories[seed] = suffix[0].split()
            m = histories[seed][:ply+1]
            if m[-1]!=move:
                raise ValueError('approach differs from game')
            records[seed].append(dict(seed=seed,source=source,ply=ply,approach=move,before=before,
                      after=after,from_distance=int(d1),to_distance=int(d2),royals=int(royals)))
    return records,histories


def intentions(r, role, ref, ab, witnesses, history):
    attack = role == 'attack'
    root = r['before'] if attack else r['after']
    mover = 'sente' if root.split()[1]=='b' else 'gote'
    origin, lion = SQUARE.findall(r['approach'])[0], SQUARE.findall(r['approach'])[-1]
    original = board(root)
    enemy = str.islower if mover=='sente' else str.isupper
    targets = {sq for sq,p in original.items() if p.lower() in ('k','+e') and enemy(p)}
    ref.cmd('position sfen '+root,'ok')
    legal = sorted(ref.cmd('legal','legal').split())
    options = {}
    for m in legal:
        child,status = pilot.after(ref,root,m)
        ply = int(child.split()[3])-1
        count = history[pilot.board_key(child)]+1
        points = pilot.terminal(status,mover,count,ply)
        cp = -pilot.static(ab,child) if points is None else None
        sq = SQUARE.findall(m)
        if attack:
            if any(s in targets and s!=sq[0] for s in sq[1:]):
                action = 'take_royal'
            elif sq[0]!=origin:
                action = 'hold'
            else:
                delta = min(distance(sq[-1],t) for t in targets) - r['from_distance']
                action = 'approach' if delta<0 else 'withdraw' if delta>0 else 'same_distance'
        else:
            action = witnesses.get(m,'other')
        options[m] = dict(move=m,sfen=child,status=status,occurrences=count,terminal_points=points,
                          terminal_reason=(None if points is None else status if status!='playing'
                                           else 'repetition' if count>=4 else 'moveLimit'),
                          incumbent_static_cp=cp, action=action)
    ranked = sorted(options.values(),key=lambda c: (-(c['incumbent_static_cp'] if c['terminal_points'] is None
                                     else 30000*(2*c['terminal_points']-1)),c['move']))
    chosen = []
    def add(candidates):
        present = {v['sfen'] for v in chosen}
        c = next((v for v in candidates if v['sfen'] not in present),None)
        if c is not None:
            chosen.append(c)
    if attack:
        add([options[r['approach']]])
        add(c for c in ranked if c['action']=='hold')
        if len(chosen)<2:
            return []
        for action in ['withdraw','same_distance','approach','take_royal','hold']:
            if len(chosen)<3:
                add(c for c in ranked if c['action']==action)
    else:
        add(c for c in ranked if c['action'] in ('escape','capture'))
        if not chosen:
            return []
        other = 'escape' if chosen[0]['action']=='capture' else 'capture'
        add(c for c in ranked if c['action']==other)
        add(c for c in ranked if c['action']=='other')
        while len(chosen)<3:
            length = len(chosen)
            add(ranked)
            if len(chosen)==length:
                break
    return chosen


def prepare():
    cfg = pilot.load(pilot.OUT/'config.json')
    gen = pilot.load(SOURCE/'config.json')
    if gen != dict(cfg['generator'],games=1024,seed=FIRST) or sha(CHECKPOINT)!=cfg['teacher']:
        raise ValueError('unexpected generator or checkpoint')
    files = {path:sha(ROOT/path) for path in cfg['files']}
    if files!=cfg['files'] or sha(pilot.NET)!=cfg['incumbent']:
        raise ValueError('labeler changed')
    design = dict(revision=revision(),driver=sha(__file__),scanner=sha(SCANNER),
            scanner_source=sha(ROOT/'research/diagnostics/lion_encounters.cpp'),teacher=cfg['teacher'],
            teacher_search=pilot.TEACHER_SEARCH,teacher_seed=642,child_budgets=[64,256],
            generator=gen,guided_seeds=[GUIDED,GUIDED+255],max_guided_ply=120,
            quotas=QUOTAS,roles=['attack','defense'],split_seed=SPLIT,bootstrap_seed=BOOT,
            primary='ordinary sibling ordering on natural held-out games, augmented distance minus augmented control',
            supplementary='guided two-royal games, two child plies, exact outcomes, old-model and broad controls',
            model_seeds=[1234200,1234201,1234202],fit='append each new train root once to the 1638 broad roots',
            rules='lishogi',repetitions=4,ply_limit=1000,cpus=list(CPUS),threads=1,gpu='none',
            label_files=files,nomination_model=sha(pilot.NET))
    manifest(OUT, design)
    if (OUT/'selection.json').exists():
        info = pilot.load(OUT/'selection.json')
        if info['plan']!=sha(OUT/'plan.json.gz'):
            raise ValueError('frozen plan differs')
        return task.read_archive(OUT/'plan.json.gz')
    with ExitStack() as stack:
        ref = stack.enter_context(closing(pilot.Player('./chushogi-gen','')))
        ref.cmd('rules lishogi','ok')
        ab = pilot.ab_player(stack,str(pilot.NET))
        records,games = sources(ref)
        flat = [r for candidates in records.values() for r in candidates]
        responses = run_scanner('defenses',[r['after']+SEP+SQUARE.findall(r['approach'])[-1] for r in flat])
        witness = { (r['seed'],r['ply']):dict(token.split(':')[::-1] for token in line.split())
                    for r,line in zip(flat,responses,strict=True) }
        info = {}
        used = protected(ref)
        plan = []
        for source, first, count in [('natural',FIRST,1024),('guided',GUIDED,256)]:
            pool = [r for r in flat if r['source']==source]
            viable = [r for r in pool if witness[r['seed'],r['ply']]]
            info[source] = dict(openings=count,approaches=len(pool),games=len({r['seed'] for r in pool}),
                    credible=len(viable),credible_games=len({r['seed'] for r in viable}),
                    royal_counts=dict(Counter(r['royals'] for r in pool)))
            rng = random.Random(SPLIT+first)
            seeds = list(range(first,first+count))
            rng.shuffle(seeds)
            for split, seeds_in_split in [('train',seeds[:count*3//5]),('test',seeds[count*3//5:])]:
                quota = QUOTAS[source][split]
                selected = 0
                for seed in seeds_in_split:
                    if selected==quota:
                        break
                    candidates = list(records.get(seed,[]))
                    rng.shuffle(candidates)
                    for r in candidates:
                        w = witness[seed,r['ply']]
                        if not w:
                            continue
                        role = ['attack','defense'][selected%2]
                        ply = r['ply']+int(role=='defense')
                        moves = games[seed][:ply]
                        history = Counter([pilot.board_key(pilot.INITIAL)])
                        ref.cmd('position sfen '+pilot.INITIAL,'ok')
                        opening_key = None
                        for i,m in enumerate(moves,1):
                            ref.cmd('move '+m,'ok')
                            sfen = ref.cmd('sfen','sfen')
                            history[pilot.board_key(sfen)] += 1
                            if i==10:
                                opening_key = task.input_key(sfen)
                        root = r['before'] if role=='attack' else r['after']
                        if sfen!=root or ref.cmd('status','status')!='playing' or max(history.values())>=4:
                            raise ValueError('history or encounter mismatch')
                        group = {task.input_key(r['before']),task.input_key(r['after']),opening_key}
                        if group & used:
                            continue
                        children = intentions(r,role,ref,ab,w,history)
                        if len(children)!=3:
                            continue
                        group.update(task.input_key(c['sfen']) for c in children)
                        if group & used:
                            continue
                        used.update(group)
                        plan.append(dict(**r,id=len(plan),split=split,role=role,moves=moves,sfen=root,
                                         defenses=w,children=children))
                        selected += 1
                        break
                if selected!=quota:
                    raise ValueError(f'{source}/{split}: {selected} of {quota} eligible games')
    pilot.archive(OUT/'plan.json.gz',plan)
    save(OUT/'selection.json',dict(coverage=info,plan=sha(OUT/'plan.json.gz')))
    return plan


def worker(job):
    cpu,rows = job
    os.sched_setaffinity(0,[cpu])
    lane = RUN/f'cpu{cpu}'
    lane.mkdir(exist_ok=True)
    with ExitStack() as stack:
        port = stack.enter_context(pilot.eval_server(str(CHECKPOINT),lane))
        az = stack.enter_context(closing(pilot.Player('./chushogi-az','',port=port)))
        ref = stack.enter_context(closing(pilot.Player('./chushogi-gen','')))
        ref.cmd('rules lishogi','ok')
        for row in rows:
            path = RUN/'labels'/f"{row['id']:03d}.json"
            if path.exists(): continue
            ref.cmd('position sfen '+pilot.INITIAL,'ok')
            history = Counter([pilot.board_key(pilot.INITIAL)])
            for move in row['moves']:
                ref.cmd('move '+move,'ok')
                history[pilot.board_key(ref.cmd('sfen','sfen'))] += 1
            if ref.cmd('sfen','sfen')!=row['sfen']:
                raise ValueError('wrong root')
            mover = 'sente' if row['sfen'].split()[1]=='b' else 'gote'
            for child in row['children']:
                if pilot.after(ref,row['sfen'],child['move'])[0]!=child['sfen']:
                    raise ValueError('illegal sampled sibling')
                pilot.target(child,ref,az,row['moves'],history,mover)
            save(path,row)


def run():
    if sys.argv[1:]==['--status']:
        print(len(list((RUN/'labels').glob('*.json'))),'/ 224 roots labeled')
        return
    os.chdir(ROOT)
    (RUN/'labels').mkdir(parents=True,exist_ok=True)
    with (RUN/'label.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan = prepare()
        print('Frozen',len(plan),'distinct games',flush=True)
        if sys.argv[1:]==['--prepare']: return
        if sys.argv[1:]: raise ValueError('expected --prepare, --status, or no arguments')
        if (OUT/'labels.json.gz').exists():
            if sha(OUT/'labels.json.gz')!=pilot.load(OUT/'label-summary.json')['labels']:
                raise ValueError('label archive changed')
            return
        start = time.monotonic()
        with ProcessPoolExecutor(len(CPUS)) as pool:
            jobs = [pool.submit(worker,(cpu,plan[i::len(CPUS)])) for i,cpu in enumerate(CPUS)]
            for f in as_completed(jobs): f.result()
        rows = [pilot.load(RUN/'labels'/f"{r['id']:03d}.json") for r in plan]
        for r,planned in zip(rows,plan,strict=True):
            for key in planned.keys()-{'children'}:
                if r[key]!=planned[key]: raise ValueError('unexpected labeled root')
            for c,frozen in zip(r['children'],planned['children'],strict=True):
                if any(c[k]!=v for k,v in frozen.items()): raise ValueError('unexpected child')
                for budget in ('64','256'):
                    label=c['labels'][budget]
                    if not 0 <= label['points'] <= 1: raise ValueError('invalid target')
                    if label['source']=='search' and (label['search']['visits']!=int(budget) or
                            abs(label['points']+label['search']['root_score']-1)>1e-8):
                        raise ValueError('invalid searched label')
                    if label['source']=='referee_one_ply_loss' and (label['points']!=0 or not c['immediate_winning_reply']):
                        raise ValueError('invalid loss witness')
        pilot.archive(OUT/'labels.json.gz',rows)
        save(OUT/'label-summary.json',dict(labels=sha(OUT/'labels.json.gz'),plan=sha(OUT/'plan.json.gz'),
              elapsed_label_seconds=time.monotonic()-start,counts=dict(Counter(
              c['labels']['256']['source'] for r in rows for c in r['children']))))
        print('Completed and verified 224 labeled roots',flush=True)


if __name__=='__main__':
    run()
