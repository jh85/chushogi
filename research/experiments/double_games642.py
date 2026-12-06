"""Generate, freeze, label and audit the new independent source games."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, wait
from contextlib import closing
import fcntl
import hashlib
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import sibling_train642 as sibling
import supervision_transfer642 as earlier
from sibling_scale642 import ordinary
from common import manifest, save, sha

pilot = sibling.pilot
ROOT = sibling.ROOT
NAME = 'double-games642'
RUN, OUT = ROOT/'research/runs'/NAME, ROOT/'research/results'/NAME
SNAP = ROOT/'research/runs/sibling-train642-vs-az642/snapshot'
SOURCE = RUN/'trajectories'
SEED, CANDIDATES, GAMES = 1664200, 1031, 967
QUOTAS = (78,527,605,604)
CORES = tuple(range(4,16))
read = pilot.load
key = sibling.input_key


def generate():
    args = [sys.executable,'-u',str(Path(__file__).with_name('searched_trajectories.py').resolve()),
            str(SOURCE),'--games',str(CANDIDATES),'--seed',str(SEED),'--workers',str(len(CORES))]
    subprocess.run(['taskset','-c','4-15',*args],cwd=SNAP,check=True)


def protocol():
    old = read(sibling.OUT/'config.json')
    gen = read(SOURCE/'config.json')
    for k in set(gen)-{'games','seed','match_module'}:
        if gen[k]!=old['generator'][k]:
            raise ValueError('source policy changed: '+k)
    files = {name:sha((SNAP if (SNAP/name).is_file() and
             (name.startswith('az/') or name.startswith('chushogi-')) else ROOT)/name)
             for name in old['label_files']}
    # This version of the match module also parses root-guard diagnostics.
    if any(files[k]!=v for k,v in old['label_files'].items() if k!='research/match.py'):
        raise ValueError('frozen labeling dependencies differ')
    if sha(SNAP/'teacher.pt')!=old['teacher'] or sha(pilot.NET)!=old['incumbent']:
        raise ValueError('changed teacher or nominating network')
    manifest(OUT,dict(design=sha(Path(__file__).with_name(NAME+'.md')),driver=sha(__file__),
        earlier=sha(sibling.OUT/'config.json'),source=gen,files=files,teacher=old['teacher'],
        incumbent=old['incumbent'],teacher_search=old['teacher_search'],cores=list(CORES),
        budgets=old['budgets'],rules=old['rules'],games=GAMES,quotas=list(QUOTAS),
        checkpoint_source=str(SNAP/'teacher.pt'),threads=1,gpu='none'))


def exclusions(ref):
    blocked,seeds = earlier.exclusions()
    blocked.update(key(s+' 1') for s in pilot.protected_boards(ref))
    suites = list(read(earlier.OUT/'config.json')['suites'].values())
    suites.append(read(earlier.OUT.parent/'supervision-rematch642/config.json')['paired_suite'])
    for group in suites:
        for item in group:
            blocked.add(key(item['sfen']))
            seeds.add(item['seed'])
    historical = set()
    for path in (earlier.BROAD,earlier.EARLIER,earlier.ROLLOUT,earlier.DEEP,earlier.OUT/'test-plan.json.gz'):
        for row in sibling.read_archive(path):
            blocked.update(key(item['sfen']) for item in [row,*row['children']])
            seed = row['seed']
            seeds.add(seed)
            if seed not in historical:
                moves = row.get('moves')
                if moves is None:
                    moves = read(sibling.RUN/'trajectories/games'/f'{seed}.json')['moves']
                ref.cmd('position sfen '+pilot.INITIAL+' moves '+' '.join(moves[:10]),'ok')
                blocked.add(key(ref.cmd('sfen','sfen')))
                historical.add(seed)
    return blocked,seeds


def plan_roots():
    path = OUT/'roots.json.gz'
    if path.exists() and (OUT/'freeze/config.json').exists():
        if sha(path)!=read(OUT/'freeze/config.json')['roots']:
            raise ValueError('changed root plan')
        return sibling.read_archive(path)
    with closing(pilot.Player('./chushogi-gen','')) as ref:
        ref.cmd('rules lishogi','ok')
        blocked,old_seeds = exclusions(ref)
        if old_seeds.intersection(range(SEED,SEED+CANDIDATES)):
            raise ValueError('source seeds overlap earlier records')
        sibling.SOURCE,sibling.SEED,sibling.GAMES = SOURCE,SEED,CANDIDATES
        openings = set()
        games,pool = sibling.replay_sources(ref,openings)
        opening_keys = {key(s+' 1') for s in openings}
        if blocked.intersection(opening_keys) or len(opening_keys)!=len(games):
            raise ValueError('source openings overlap')
        blocked.update(opening_keys)
        seen = set()
        def eligible(sample):
            _,s = sample
            if key(s) in seen or key(s) in blocked:
                return False
            ref.cmd('position sfen '+s,'ok')
            moves = ref.cmd('legal','legal').split()
            boards = {pilot.after(ref,s,m)[0] for m in moves}
            return len(boards)>=3 and all(key(b) not in blocked for b in boards)

        rng = random.Random(SEED)
        early = {}
        for seed,samples in pool.items():
            choices = [p for p in samples if 10<=p[0]<100]
            rng.shuffle(choices)
            first = next((p for p in choices if eligible(p)),None)
            if first is not None and key(first[1]) not in seen:
                early[seed] = first
                seen.add(key(first[1]))
            if len(early)==GAMES:
                break
        if len(early)!=GAMES:
            raise ValueError('too few independent candidate games')
        # Reserve these early inputs until every selected seed has appeared.
        roots,counts = [],Counter()
        def add(seed,sample,phase):
            ply,s = sample
            roots.append(dict(seed=seed,ply=ply,sfen=s,split='train',phase=phase))
            seen.add(key(s))
            counts[seed]+=1

        for (lo,hi,_,phase),quota in zip(pilot.QUOTAS,QUOTAS,strict=True):
            options = {s:[p for p in pool[s] if lo<=p[0]<hi] for s in early}
            options = {s:v for s,v in options.items() if v}
            for v in options.values():
                rng.shuffle(v)
            if lo==10:
                missing = [s for s in early if not counts[s]]
                if len(missing)>quota:
                    raise ValueError('early quota cannot cover every source game')
                for s in missing:
                    add(s,early[s],phase)
                quota-=len(missing)
                seen.difference_update(key(early[s][1]) for s in early if s not in missing)
            while quota and options:
                minimum = min(counts[s] for s in options)
                seed = rng.choice([s for s in options if counts[s]==minimum])
                sample = options[seed].pop()
                if not options[seed]:
                    del options[seed]
                if eligible(sample):
                    add(seed,sample,phase)
                    quota-=1
            if quota:
                raise ValueError(f'insufficient eligible samples in band {lo}')
        if len(counts)!=GAMES or len(roots)!=sum(QUOTAS) or len({key(r['sfen']) for r in roots})!=len(roots):
            raise ValueError('incorrect source cohort')
        rng.shuffle(roots)
        for i,r in enumerate(roots):
            r['id']=i
        pilot.archive(path,roots)
        pilot.archive(OUT/'source-games.json.gz',{s:games[s] for s in early})
        manifest(OUT/'freeze',dict(protocol=sha(OUT/'config.json'),roots=sha(path),
            games=sha(OUT/'source-games.json.gz'),source_game_seeds=sorted(counts),
            protected_inputs=len(blocked),protected_sha256=hashlib.sha256(b''.join(sorted(blocked))).hexdigest()))
        return roots


def label(job):
    sibling.RUN,sibling.SOURCE = RUN,SOURCE
    sibling.worker(job)


def audit(plan):
    rows = []
    for r in plan:
        row = read(RUN/'labels'/f"{r['id']:04d}.json")
        children = row['children']
        if any(row[k]!=v for k,v in r.items()) or len({c['sfen'] for c in children})!=3 or len(children)!=3:
            raise ValueError('label differs from frozen root plan')
        for c in children:
            if set(c['labels'])!={'64','256'}:
                raise ValueError('missing search budget')
            for budget,t in c['labels'].items():
                a = t['search']
                if not 0<=t['points']<=1:
                    raise ValueError('invalid target')
                if t['source']=='board_or_history':
                    ok = a is None and t['points']==c['terminal_points']
                elif t['source']=='referee_one_ply_loss':
                    ok = bool(c['immediate_winning_reply']) and t['points']==0
                else:
                    ok = (abs(t['points']+a['root_score']-1)<1e-8 and
                          (t['source']=='teacher_mate' and a['proven_mate'] or
                           t['source']=='search' and a['visits']==int(budget)))
                if not ok:
                    raise ValueError('invalid search label or perspective')
        rows.append(row)
    pilot.archive(OUT/'labels.json.gz',rows)
    effective = {r['seed'] for r in rows if any(ordinary(c) for c in r['children'])}
    save(OUT/'label-summary.json',dict(roots=len(rows),games=len({r['seed'] for r in rows}),
         contributing_games=len(effective),ordinary_children=sum(ordinary(c) for r in rows for c in r['children']),
         teacher=read(OUT/'config.json')['teacher'],labels=sha(OUT/'labels.json.gz')))


def status():
    print('Generated',len(list((SOURCE/'games').glob('*.json'))),'/',CANDIDATES,
          'candidate games; labeled',len(list((RUN/'labels').glob('*.json'))),'/',sum(QUOTAS),
          'roots; graded',len(list(OUT.glob('w*-s*/epoch-*.json'))),'/ 48 checkpoints.',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--status',action='store_true')
    if parser.parse_args().status:
        status()
        return
    os.chdir(ROOT)
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'data.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        generate()
        protocol()
        os.chdir(SNAP)
        plan = plan_roots()
        (RUN/'labels').mkdir(exist_ok=True)
        remaining = [r for r in plan if not (RUN/'labels'/f"{r['id']:04d}.json").is_file()]
        print('Root plan frozen;',len(remaining),'roots left to label',flush=True)
        start = time.monotonic()
        if remaining:
            with ProcessPoolExecutor(len(CORES)) as pool:
                pending = {pool.submit(label,(cpu,SNAP/'teacher.pt',remaining[i::len(CORES)]))
                           for i,cpu in enumerate(CORES)}
                while pending:
                    done,pending = wait(pending,timeout=60)
                    for future in done:
                        future.result()
                    status()
        audit(plan)
        print('Label audit complete;',round(time.monotonic()-start,1),'seconds this invocation',flush=True)


if __name__=='__main__':
    main()
