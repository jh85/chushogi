"""Stage, label and summarize 256 fresh chu shogi roots with the frozen 642 teacher."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
import fcntl
import gzip
from itertools import combinations
import json
import os
from pathlib import Path
import random
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'research/diagnostics'))
from move_ranking import (INITIAL, TEACHER_SEARCH, Player, ab_player, after, board_key,
                          eval_server, mover_points, search, static, terminal)
from common import manifest, revision, save, sha
from match import opening

RUN = ROOT/'research/runs/sibling-pilot642'
GAMES = RUN/'trajectories'
OUT = ROOT/'research/results/sibling-pilot642'
NET = ROOT/'research/results/material-prior642/candidate.nnue'
SEED = 1134200
CPUS = (4,5,6,7)
QUOTAS = ((500,1000,12,'late'), (250,500,73,'late'), (100,250,85,'middle'), (10,100,86,'early'))
BUDGETS = (64,256)


def load(path):
    return json.loads(path.read_text())


def archive(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(gzip.compress(json.dumps(data,separators=(',',':')).encode(), mtime=0))
    tmp.replace(path)


def protected_boards(ref):
    boards = {board_key(INITIAL)}
    for name in ('teacher-match642','material-prior642-250','material-prior642-vs-az642',
                 'pvs642-250','fast-qleaf642-250'):
        boards.update(board_key(o['sfen']) for o in load(OUT.parent/name/'config.json')['openings'])
    for seed in [*range(864200,864680), *range(894200,894216), 1124199]:
        opening(ref,10,seed)
        boards.add(board_key(ref.cmd('sfen','sfen')))
    for f in (ROOT/'tests/tsume').glob('*.json'):
        boards.add(board_key(load(f)['sfen']))
    for line in (ROOT/'tests/perft_cases.tsv').read_text().splitlines():
        boards.add(board_key(line.split('\t')[0]))
    for f in (OUT.parent/'move-ranking642').glob('[0-9]*.json'):
        boards.update(board_key(r['sfen']) for r in load(f))
    for f in (ROOT/'research/runs/distill642/test-games').glob('*.tsv'):
        boards.update(board_key(line.split('\t')[0]) for line in f.read_text().splitlines())
    return boards


def prepare(checkpoint):
    from distill642_games import vector_key
    old = load(OUT.parent/'move-ranking642/config.json')
    hashes = {n:sha(n) for n in ('chushogi-ab','chushogi-az','chushogi-gen','az/eval_server.py',
              'az/eval_match.py','az/model.py','research/match.py','research/train.py',
              'research/experiments/searched_trajectories.py','research/experiments/distill642_games.py',
              'research/diagnostics/move_ranking.py','research/experiments/sibling_pilot642.py')}
    for name in ('chushogi-ab','chushogi-az','chushogi-gen','az/eval_server.py','az/model.py'):
        if hashes[name] != old['files'][name]:
            raise ValueError(f'{name} differs from audited engine')
    teacher, net = sha(checkpoint), sha(NET)
    if teacher != old['teacher'] or net != load(OUT.parent/'material-prior642/config.json')['files'][str(NET.relative_to(ROOT))]:
        raise ValueError('unexpected teacher or incumbent weights')
    gen = load(GAMES/'config.json')
    if (gen['games'], gen['seed'], gen['engine'], gen['referee'], gen['rules'], gen['repeat'], gen['cap']) != (
            128, SEED, hashes['chushogi-ab'], hashes['chushogi-gen'], 'lishogi',4,1000):
        raise ValueError('unexpected source trajectory set')
    seeds = list(range(SEED,SEED+128))
    manifest(OUT,dict(revision=revision(), files=hashes, teacher=teacher, incumbent=net,
                      generator=gen, trajectories={str(s):sha(GAMES/'games'/f'{s}.json') for s in seeds},
                      seed=SEED, quotas=[list(q) for q in QUOTAS], root_budget=64, child_budgets=list(BUDGETS),
                      incumbent_depth=3, qdepth=2, pvs=False, teacher_search=TEACHER_SEARCH,
                      cpus=list(CPUS), gpu='none', batch=1, teacher_seed=642,
                      perspective='original mover expected points = 1 - child root_score'))
    with closing(Player('./chushogi-gen','')) as ref:
        ref.cmd('rules lishogi','ok')
        blocked = protected_boards(ref)
        pool = defaultdict(list)
        games = {}
        for seed in seeds:
            g = load(GAMES/'games'/f'{seed}.json')
            table = GAMES/f'{seed}.tsv'
            if sha(table) != g['data_sha256']:
                raise ValueError('source SFEN checksum mismatch')
            sampled = {int(s.split()[3])-1:s for s,*_ in
                       (line.split('\t') for line in table.read_text().splitlines())}
            ref.cmd('position sfen '+INITIAL,'ok')
            history = Counter([board_key(INITIAL)])
            reason = 'playing'
            for ply,move in enumerate(g['moves'],1):
                if reason != 'playing':
                    raise ValueError('source continued after an ending')
                ref.cmd('move '+move,'ok')
                sfen = ref.cmd('sfen','sfen')
                key = board_key(sfen)
                history[key] += 1
                reason = ref.cmd('status','status')
                if reason == 'playing':
                    if history[key] >= 4:
                        reason = 'repetition'
                    elif ply >= 1000:
                        reason = 'moveLimit'
                if ply == 10 and key in blocked:
                    raise ValueError(f'non-fresh opening at seed {seed}')
                if ply == 10:
                    blocked.add(key)
                if ply in sampled:
                    if reason != 'playing' or sfen != sampled[ply]:
                        raise ValueError('invalid sampled SFEN or trajectory ending')
                    pool[seed].append((ply,sfen))
            if reason != g['status'] or len(sampled) != len(pool[seed]):
                raise ValueError('source replay differs from logged game')
            games[seed] = dict(moves=g['moves'], status=reason)
        plan, used_inputs, per_game = [], set(), Counter()
        rng = random.Random(SEED)
        for start,end,quota,phase in QUOTAS:
            groups = {}
            for seed in seeds:
                choices = [(ply,s) for ply,s in pool[seed] if start <= ply < end and board_key(s) not in blocked]
                rng.shuffle(choices)
                if choices:
                    groups[seed] = choices
            for _ in range(quota):
                while groups:
                    fewest = min(per_game[s] for s in groups)
                    seed = rng.choice([s for s in groups if per_game[s] == fewest])
                    ply,sfen = groups[seed].pop()
                    if not groups[seed]:
                        del groups[seed]
                    key = vector_key(sfen)
                    if key in used_inputs:
                        continue
                    ref.cmd('position sfen '+sfen,'ok')
                    moves = ref.cmd('legal','legal').split()
                    successors = {board_key(after(ref,sfen,m)[0]) for m in moves}
                    if len(successors) < 3 or not successors.isdisjoint(blocked):
                        continue
                    used_inputs.add(key)
                    per_game[seed] += 1
                    plan.append(dict(seed=seed, ply=ply, phase=phase, sfen=sfen))
                    break
                else:
                    raise ValueError(f'insufficient eligible roots in plies {start}–{end-1}')
        rng.shuffle(plan)
        for i,r in enumerate(plan):
            r['id'] = i
        manifest(OUT/'roots',dict(positions=plan))
        archive(OUT/'trajectories.json.gz',games)
        return plan


def analysis(az, moves, budget):
    az.cmd('seed 642','ok')
    az.cmd('position sfen '+INITIAL+' moves '+' '.join(moves),'ok')
    reply = json.loads(az.cmd(TEACHER_SEARCH.replace('--sims 64',f'--sims {budget}'),'analysis'))
    mover_points(reply['root_score'])
    if not reply['proven_mate']:
        w,d,l = reply['root_wdl']
        if abs(w+d+l-1)>2e-5 or abs(w + d/2 - reply['root_value'])>2e-5:
            raise ValueError('AZ value disagrees with win + draw/2')
    return reply


def target(child, ref, az, moves, history, side):
    exact = child['terminal_points']
    source = 'board_or_history' if exact is not None else 'search'
    child['immediate_winning_reply'] = None
    child['labels'] = {}
    if exact is None:
        ref.cmd('position sfen '+child['sfen'],'ok')
        replies = set(ref.cmd('legal','legal').split())
        for reply in sorted(replies):
            gc, status = after(ref,child['sfen'],reply)
            key = board_key(gc)
            count = history[key] + int(key == board_key(child['sfen'])) + 1
            if terminal(status,side,count,len(moves)+2) == 0:
                child['immediate_winning_reply'] = reply
                source, exact = 'referee_one_ply_loss', 0.
                break
    for budget in BUDGETS:
        if child['terminal_points'] is not None:
            child['labels'][str(budget)] = dict(points=exact, source=source, search=None)
            continue
        a = analysis(az, moves+[child['move']],budget)
        if a['best_move'] not in replies:
            raise ValueError('teacher returned an illegal reply')
        searched = mover_points(a['root_score'])
        record = {k:a[k] for k in ('root_score','root_value','root_wdl','visits','best_move','proven_mate',
                   'all_root_moves_lost','selected_loss_plies','root_prior_occurrences','search_wall_seconds')}
        tag = 'teacher_mate' if a['proven_mate'] else 'search'
        child['labels'][str(budget)] = dict(points=searched if exact is None else exact,
                                           source=tag if exact is None else source, search=record)


def measure_root(r, moves, ref, az, ab):
    ref.cmd('position sfen '+INITIAL,'ok')
    history = Counter([board_key(INITIAL)])
    for m in moves:
        ref.cmd('move '+m,'ok')
        history[board_key(ref.cmd('sfen','sfen'))] += 1
    sfen = ref.cmd('sfen','sfen')
    if sfen != r['sfen'] or ref.cmd('status','status') != 'playing' or history[board_key(sfen)] >= 4:
        raise ValueError('wrong or terminal root')
    legal = sorted(ref.cmd('legal','legal').split())
    side = 'sente' if sfen.split()[1]=='b' else 'gote'
    ab.send('position startpos moves '+' '.join(moves))
    cp, incumbent = search(ab,3)
    root = analysis(az,moves,64)
    teacher = root['best_move']
    if incumbent not in legal or teacher not in legal:
        raise ValueError('expected legal root choices')
    priors = {v['move']:v['prior'] for v in root['moves']}
    pieces = sum(c.isalpha() for c in sfen.split()[0])
    options = {}
    for m in legal:
        child,status = after(ref,sfen,m)
        count = history[board_key(child)]+1
        value = terminal(status,side,count,len(moves)+1)
        reason = status if status != 'playing' else ('repetition' if count >= 4 else 'moveLimit' if len(moves)+1 >= 1000 else None)
        options[m] = dict(move=m,sfen=child,status=status,occurrences=count,terminal_points=value,terminal_reason=reason,
                          captures=pieces-sum(c.isalpha() for c in child.split()[0]),promotes=m.endswith('+'),
                          teacher_prior=priors.get(m), incumbent_static_cp=-static(ab,child) if value is None else None)
    selected = [options[incumbent]]
    if options[teacher]['sfen'] != selected[0]['sfen']:
        selected.append(options[teacher])
    def order(c):
        score = c['incumbent_static_cp'] if c['terminal_points'] is None else 30000*(2*c['terminal_points']-1)
        return (-(c['teacher_prior'] or 0), -score, c['move'])
    while len(selected) < 3:
        chosen = {c['sfen'] for c in selected}
        classes = {(c['captures'],c['promotes']) for c in selected}
        pool = sorted((c for c in options.values() if c['sfen'] not in chosen),key=order)[:8]
        selected.append(next((c for c in pool if (c['captures'],c['promotes']) not in classes),pool[0]))
    for child in selected:
        child['nominated_by'] = [name for name, move in (('incumbent',incumbent),('teacher',teacher))
                                 if options[move]['sfen'] == child['sfen']] or ['alternative']
        target(child,ref,az,moves,history,side)
    return dict(**r, side=side, legal_moves=len(legal), incumbent_move=incumbent, incumbent_search_cp=cp,
                teacher_move=teacher, teacher_root_visits=root['visits'],
                teacher_root_seconds=root['search_wall_seconds'], children=selected)


def worker(job):
    cpu, checkpoint, roots = job
    os.sched_setaffinity(0,[cpu])
    lane = RUN/f'cpu{cpu}'
    lane.mkdir(exist_ok=True)
    with ExitStack() as stack:
        port = stack.enter_context(eval_server(checkpoint,lane))
        az = stack.enter_context(closing(Player('./chushogi-az','',port=port)))
        ref = stack.enter_context(closing(Player('./chushogi-gen','')))
        ref.cmd('rules lishogi','ok')
        ab = ab_player(stack,str(NET))
        for r in roots:
            path = RUN/'labels'/f"{r['id']:03d}.json"
            if not path.exists():
                moves = load(GAMES/'games'/f"{r['seed']}.json")['moves'][:r['ply']]
                save(path,measure_root(r,moves,ref,az,ab))


def summarize(rows):
    stats = Counter()
    spreads = []
    for r in rows:
        children = r['children']
        p = [c['labels']['256']['points'] for c in children]
        spreads.append(100*(max(p)-min(p)))
        for a,b in combinations(children,2):
            gaps = [a['labels'][str(k)]['points']-b['labels'][str(k)]['points'] for k in BUDGETS]
            stats['pairs'] += 1
            stats['within_one_pp_256'] += abs(gaps[1]) <= .01
            stats['reversed'] += gaps[0]*gaps[1]<0
            stats['agreed'] += gaps[0]*gaps[1]>0
            stats['tied_at_either_budget'] += gaps[0]*gaps[1]==0
    return dict(roots=len(rows), games=len({r['seed'] for r in rows}),
                median_root_spread_pp=statistics.median(spreads), comparisons=dict(stats),
                sources_256=dict(Counter(c['labels']['256']['source'] for r in rows for c in r['children'])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=Path('/home/ei/Downloads/iter_0642.pt'))
    parser.add_argument('--status',action='store_true')
    args = parser.parse_args()
    if args.status:
        if (OUT/'summary.json').exists():
            print((OUT/'summary.json').read_text())
        else:
            print(f"{len(list((RUN/'labels').glob('*.json')))}/256 roots labeled")
        return
    checkpoint = str(args.checkpoint.resolve())
    os.chdir(ROOT)
    if not set(CPUS)<=os.sched_getaffinity(0):
        raise ValueError('expected CPUs 4–7')
    (RUN/'labels').mkdir(parents=True,exist_ok=True)
    with (RUN/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan = prepare(checkpoint)
        print(f'Fixed {len(plan)} roots. Starting four workers.',flush=True)
        with ProcessPoolExecutor(max_workers=len(CPUS)) as pool:
            list(pool.map(worker,[(cpu,checkpoint,plan[i::len(CPUS)]) for i,cpu in enumerate(CPUS)]))
        rows = [load(RUN/'labels'/f"{r['id']:03d}.json") for r in plan]
        for r,row in zip(plan,rows,strict=True):
            if any(row[k]!=v for k,v in r.items()) or len(set(c['sfen'] for c in row['children']))!=3:
                raise ValueError('label identity differs from frozen plan')
        archive(OUT/'labels.json.gz',rows)
        report = dict(all=summarize(rows),phase={p:summarize([r for r in rows if r['phase']==p])
                                                for p in ('early','middle','late')},
                      labels_sha256=sha(OUT/'labels.json.gz'))
        save(OUT/'summary.json',report)
        print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
