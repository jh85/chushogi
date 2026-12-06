"""Direct paired rematch of the promoted evaluation against the frozen AZ 642 player."""
from collections import Counter
from contextlib import closing
import fcntl
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np
import guard_vs_az642 as historical
import supervision_rematch642 as confirmation
from common import manifest, save, sha

pilot, prev = confirmation.pilot, confirmation.prev
SNAP, A = historical.SNAP, confirmation.A
NAME = 'promoted-vs-az642'
RUN, OUT = prev.ROOT/'research/runs'/NAME, prev.ROOT/'research/results'/NAME
DESIGN = Path(__file__).with_name(NAME+'.md')
FIRST, BOOT = 1614200, 1624200
CELLS = historical.CELLS


def new_openings():
    blocked, seeds = pilot.exclusions()
    groups = list(prev.load(pilot.OUT/'config.json')['suites'].values())
    groups.append(prev.load(confirmation.OUT/'config.json')['paired_suite'])
    for group in groups:
        for row in group:
            blocked.add(pilot.sibling.input_key(row['sfen']))
            seeds.add(row['seed'])
    for row in pilot.study.read_archive(pilot.OUT/'test-plan.json.gz'):
        blocked.update(pilot.sibling.input_key(child['sfen']) for child in [row, *row['children']])
    with closing(prev.Player(str(SNAP/'chushogi-gen'), '')) as ref:
        ref.cmd('rules lishogi', 'ok')
        seen = set()
        for dataset in (pilot.BROAD, pilot.EARLIER, pilot.ROLLOUT):
            for row in pilot.study.read_archive(dataset):
                seed = row['seed']
                if seed in seen:
                    continue
                seen.add(seed)
                if dataset == pilot.BROAD:
                    moves = prev.load(pilot.sibling.SOURCE/'games'/f'{seed}.json')['moves']
                else:
                    moves = row['moves']
                if len(moves) < 10:
                    raise ValueError(f'short training trajectory {seed}')
                ref.cmd('position sfen '+prev.INITIAL+' moves '+' '.join(moves[:10]), 'ok')
                blocked.add(pilot.sibling.input_key(ref.cmd('sfen', 'sfen')))
        suite, skipped = [], []
        seed = FIRST
        while len(suite) < max(CELLS.values()):
            moves, _ = prev.opening(ref, 10 if suite else 0, seed)
            sfen = ref.cmd('sfen', 'sfen')
            key = pilot.sibling.input_key(sfen)
            if seed in seeds or (suite and key in blocked):
                skipped.append(seed)
            else:
                blocked.add(key)
                suite.append(dict(pair=len(suite), seed=seed, moves=moves, sfen=sfen))
            seed += 1
    return dict(openings=suite, skipped_seeds=skipped)


def prepare():
    old = prev.load(historical.OUT/'config.json')
    promoted = prev.load(confirmation.OUT/'match-summary.json')
    if not promoted['promotion_supported'] or sha(A) != promoted['candidate']:
        raise ValueError('candidate does not match promotion record')
    for name, digest in old['files'].items():
        if sha(SNAP/name) != digest:
            raise ValueError('snapshot mismatch '+name)
    if sha(pilot.sibling.CHECKPOINT) != old['files']['teacher.pt']:
        raise ValueError('downloaded checkpoint differs from frozen teacher')
    cfg = {k: old[k] for k in (
        'files','revision','options_a','options_b','az_max_sims','az_batch','az_mate_nodes','az_probe_depth',
        'az_probe_nodes','az_opening_sampling_plies','az_perpetual_check_guard','grace_ms','cap','repetitions',
        'rules','teacher_step','threads_per_game','qdepth','gpu','cpu','evaluation','cores','pairs','primary_ms',
        'early_stop','decision','termination','endpoint','allocation','resamples')}
    if cfg['options_a'] != prev.load(pilot.OUT/'config.json')['options']:
        raise ValueError('promotion search settings differ')
    cfg.update(protocol_sha256=sha(DESIGN), driver=sha(__file__), previous_match=sha(historical.OUT/'config.json'),
               confirmation=sha(confirmation.OUT/'match-summary.json'), candidate=sha(A), candidate_path=str(A),
               teacher='iter_0642.pt', first_seed=FIRST, bootstrap_seed=BOOT)
    original = OUT/'before-first-dispatch'/'config.json'
    cfg['original_opening_manifest'] = sha(original)
    if original.is_file():
        saved = prev.load(original)
        cfg.update({key:saved[key] for key in ('openings','skipped_seeds')})
    else:
        cfg.update(new_openings())
    manifest(OUT,cfg)
    return cfg


def folder(ms,pair):
    return RUN/str(ms)/f'pair-{pair:04d}'


def start(ms,row,cpu,cfg,foreign,core_load):
    path = folder(ms,row['pair'])
    path.mkdir(exist_ok=True,parents=True)
    if not (path/'dispatch.json').exists():
        save(path/'dispatch.json',dict(core=cpu,foreign_busy_cpus=round(foreign,2),physical_core_busy=round(core_load,3),unix=time.time()))
    args = [sys.executable,'research/match.py',path,'--a',A,'--b','az','--checkpoint','teacher.pt',
            '--cpu',cpu,'--pairs',1,'--seed',row['seed'],'--opening',10,'--ms',ms,'--qdepth',cfg['qdepth'],
            '--grace',cfg['grace_ms'],'--az-sims',cfg['az_max_sims'],'--az-batch',cfg['az_batch'],
            '--az-mate-nodes',cfg['az_mate_nodes'],'--az-probe-depth',cfg['az_probe_depth'],
            '--az-probe-nodes',cfg['az_probe_nodes']]
    if row['moves']:
        args.append('--all-openings')
    for option in cfg['options_a']:
        args.extend(['--opt-a',option])
    with (path/'worker.log').open('a') as log:
        return subprocess.Popen(list(map(str,args)),cwd=SNAP,stdout=log,stderr=subprocess.STDOUT)


def cpu_ticks():
    counters = {}
    for line in Path('/proc/stat').read_text().splitlines():
        name,*values = line.split()
        if name.startswith('cpu') and name[3:].isdigit():
            counters[int(name[3:])] = sum(int(values[i]) for i in (0,1,2,5,6,7))
    return counters


def play(cfg):
    # Interleave clocks so a single long tail of slow games is less likely.
    pending = [(ms,r) for r in cfg['openings'] for ms in CELLS if r['pair']<CELLS[ms]
               and not (folder(ms,r['pair'])/'summary.json').exists()]
    active = {}
    siblings = {cpu: [int(thread) for thread in
               Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list').read_text().strip().split(',')]
               for cpu in cfg['cores']}
    hz = os.sysconf('SC_CLK_TCK')
    last_cpu = cpu_ticks()
    last = confirmation.ticks()
    while pending or active:
        time.sleep(5)
        for cpu,(worker,path) in list(active.items()):
            if worker.poll() is None:
                continue
            if worker.returncode:
                raise RuntimeError(f'worker exited at {path}, see worker.log')
            del active[cpu]
        now = confirmation.ticks()
        sample = (now[0]-last[0])*hz
        foreign = max(0,(now[1]-last[1])/sample)
        current_cpu = cpu_ticks()
        load = {cpu:sum(current_cpu[i]-last_cpu[i] for i in threads)/sample for cpu,threads in siblings.items()}
        last_cpu = current_cpu
        last = now
        limit = min(len(cfg['cores']), max(0,math.floor(15-foreign)))
        for cpu in sorted(cfg['cores'],key=lambda c:(load[c],c)):
            idle_lane = not active and load[cpu]<0.10
            if (len(active)>=limit and not idle_lane) or not pending:
                break
            if cpu in active:
                continue
            for index,(ms,row) in enumerate(pending):
                dispatch = folder(ms,row['pair'])/'dispatch.json'
                if not dispatch.exists() or prev.load(dispatch)['core']==cpu:
                    break
            else:
                continue
            pending.pop(index)
            active[cpu] = (start(ms,row,cpu,cfg,foreign,load[cpu]),folder(ms,row['pair']))


def collect(ms,cfg):
    games,blocks = [],[]
    for row in cfg['openings'][:CELLS[ms]]:
        path = folder(ms,row['pair'])
        block = prev.load(path/'config.json')
        expected = dict(a=str(A),b='az',checkpoint='teacher.pt',pairs=1,cpu=prev.load(path/'dispatch.json')['core'],
            seed=row['seed'],ms=ms,opening=10,all_openings=bool(row['moves']),opt_a=cfg['options_a'],opt_b=[],
            grace=cfg['grace_ms'],qdepth=cfg['qdepth'],threads=1,gpu='none',rules=cfg['rules'],cap=cfg['cap'],
            occurrences=cfg['repetitions'],az_sims=cfg['az_max_sims'],az_batch=cfg['az_batch'],
            az_mate_nodes=cfg['az_mate_nodes'],az_probe_depth=cfg['az_probe_depth'],az_probe_nodes=cfg['az_probe_nodes'])
        if any(block[k]!=v for k,v in expected.items()):
            raise ValueError(f'changed match settings at {path}')
        for name,digest in block['files'].items():
            expected_digest = cfg['candidate'] if name==str(A) else cfg['files'][str((SNAP/name).relative_to(SNAP))]
            if digest != expected_digest:
                raise ValueError('changed player or runner '+name)
        blocks.append(block)
        for side in (0,1):
            g = prev.load(path/f'game-0000-{side}.json')
            if (g['pair'],g['side_a'],g['opening'],g['moves'][:g['opening']]) != (0,side,len(row['moves']),row['moves']):
                raise ValueError(f'opening or side mismatch at {path}')
            games.append(dict(g,pair=row['pair'],cpu=block['cpu']))
    scores = [g['score'] for g in games]
    pairs = np.array(scores).reshape(-1,2).mean(axis=1)
    rng = np.random.default_rng(BOOT+ms)
    ci = np.quantile(rng.choice(pairs,(cfg['resamples'],len(pairs))).mean(axis=1),[.025,.975]).tolist()
    result = dict(ms=ms,games=len(games),pairs=len(pairs),wins=scores.count(1),draws=scores.count(.5),
        losses=scores.count(0),score=statistics.mean(scores),paired95=ci,pair_scores=pairs.tolist(),
        by_color={c:statistics.mean(scores[i::2]) for i,c in enumerate(('sente','gote'))},
        reasons=dict(Counter(g['reason'] for g in games)),candidate=cfg['candidate'],teacher=cfg['files']['teacher.pt'],
        protocol=sha(OUT/'config.json'))
    for is_nnue,key in [(True,'nnue'),(False,'az')]:
        moves = [m for g in games for i,m in enumerate(g['trace'],g['opening']) if (i%2==g['side_a'])==is_nnue]
        result[key] = dict(decisions=len(moves),median_nodes=statistics.median(m['nodes'] for m in moves),
            median_ms=statistics.median(m['us'] for m in moves)/1000,decision_hours=sum(m['us'] for m in moves)/3.6e9,
            time_losses=sum(g['reason']=='time' and g['score']==int(not is_nnue) for g in games))
        if is_nnue:
            result[key].update(median_depth=statistics.median(m['depth'] for m in moves),
                               guard_probes=sum(m['guardprobes'] for m in moves))
    tmp = OUT/f'pending-{ms}.gz'
    historical.study.pilot.archive(tmp,{str(ms):dict(config=dict(pairs=len(pairs),blocks=blocks),games=games,summary=result)})
    subprocess.run([sys.executable,'tests/ab_replay.py',tmp],cwd=SNAP,check=True)
    dest = OUT/f'games-{ms}.json.gz'
    tmp.replace(dest)
    save(OUT/f'summary-{ms}.json',dict(result,archive=sha(dest)))
    print(ms,result['wins'],result['draws'],result['losses'],result['score'],ci,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--status']:
        for ms,n in CELLS.items():
            print(ms,'ms:',len(list((RUN/str(ms)).glob('pair-*/game-*.json'))),'/',2*n,'games,',
                  len(list((RUN/str(ms)).glob('pair-*/summary.json'))),'/',n,'complete pairs')
    elif not sys.argv[1:]:
        os.chdir(prev.ROOT)
        RUN.mkdir(exist_ok=True,parents=True)
        with (RUN/'run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            cfg = prepare()
            cores = cfg['cores']
            if not set(cores)<=os.sched_getaffinity(0) or len({
                Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read_text()
                for c in cores})!=len(cores):
                raise ValueError('expected separate physical cores')
            print('Verified both players and froze opening suite.',flush=True)
            play(cfg)
            for ms in CELLS:
                collect(ms,cfg)
    else:
        raise SystemExit('use --status or no arguments')
