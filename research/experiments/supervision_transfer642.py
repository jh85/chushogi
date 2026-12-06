"""Freeze fresh source games, nominations and reserved match openings before fitting."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
from multiprocessing import get_context
from multiprocessing.util import Finalize
from pathlib import Path
import fcntl
import os
import time

import strong_continuations642 as study
import sibling_train642 as sibling
from common import manifest, revision, save, sha

prev = study.prev
NAME = 'supervision-transfer642'
OUT = prev.ROOT/'research/results'/NAME
RUN = prev.ROOT/'research/runs'/NAME
DESIGN = Path(__file__).with_name(NAME+'.md')
FIRST, MATCH_FIRST, BOOT = 1564200, 1574200, 1584200
CORES = prev.CORES
FIT_SEEDS = [1234200, 1234201, 1234202]
BROAD = sibling.OUT/'labels.json.gz'
EARLIER = prev.ROOT/'research/results/lion-encounters642/labels.json.gz'
ROLLOUT = prev.OUT/'labels.json.gz'
DEEP = study.OUT/'training-data.json.gz'
TENSORS = study.OUT/'training-tensors.npz'


def exclusions():
    keys, seeds = set(), set()
    for path in (BROAD, EARLIER, ROLLOUT):
        for row in study.read_archive(path):
            seeds.add(row['seed'])
            keys.update(sibling.input_key(v['sfen']) for v in [row, *row['children']])
    for path in OUT.parent.rglob('config.json'):
        if OUT in path.parents:
            continue
        cfg = prev.load(path)
        groups = [cfg.get('openings'), cfg.get('positions'), *cfg.get('suites', {}).values()]
        for group in groups:
            if isinstance(group, list):
                for row in group:
                    if isinstance(row, dict) and 'sfen' in row:
                        keys.add(sibling.input_key(row['sfen']))
                        if 'seed' in row:
                            seeds.add(row['seed'])
    return keys, seeds


def protocol(blocked, old_seeds):
    old = prev.load(prev.OLD)
    for name, digest in old['files'].items():
        if sha(prev.SNAP/name) != digest:
            raise ValueError('changed frozen file '+name)
    selection = prev.load(study.OUT/'data-selection.json')
    assert selection['tensors'] == sha(TENSORS) and selection['training'] == sha(DEEP)
    suites = {}
    with closing(prev.Player(str(prev.SNAP/'chushogi-gen'), '')) as ref:
        ref.cmd('rules lishogi', 'ok')
        for suite, first, count in [('source', FIRST, 72), ('match', MATCH_FIRST, 96)]:
            items = []
            for i in range(count):
                seed = first+i
                moves, _ = prev.opening(ref, 10, seed)
                sfen = ref.cmd('sfen','sfen')
                key = sibling.input_key(sfen)
                if key in blocked or seed in old_seeds:
                    raise ValueError(f'overlapping opening {seed}')
                blocked.add(key)
                old_seeds.add(seed)
                item = dict(id=i, seed=seed, moves=moves, sfen=sfen)
                if suite == 'source':
                    item.update(side_ab=i%2, split='test', windows=[i%3,(i+1)%3])
                items.append(item)
            suites[suite] = items
    cfg = dict(design=sha(DESIGN), driver=sha(__file__), source_driver=sha(prev.__file__),
        revision=revision(), files=old['files'], cores=list(CORES), suites=suites, options=prev.OPTIONS,
        fit_seeds=FIT_SEEDS, training_files={str(p.relative_to(prev.ROOT)):sha(p) for p in
        (BROAD, EARLIER, ROLLOUT, DEEP, TENSORS)}, bootstrap=BOOT, source_work=list(prev.SOURCE))
    manifest(OUT,cfg)
    return cfg


def start_worker(queue):
    core = queue.get()
    os.sched_setaffinity(0,[core])
    os.chdir(prev.SNAP)
    lane = RUN/f'cpu{core:02d}'
    lane.mkdir(exist_ok=True)
    global engines, referee
    stack = ExitStack()
    Finalize(None, stack.close, exitpriority=10)
    port = stack.enter_context(prev.eval_server('teacher.pt', lane))
    engines = prev.players(stack, port)
    referee = stack.enter_context(closing(prev.Player('./chushogi-gen','')))
    referee.cmd('rules lishogi','ok')


def generate(spec):
    path = RUN/f"source-{spec['seed']}.json"
    if path.exists():
        return
    t = time.monotonic()
    g = prev.play_game(engines, referee, spec['moves'], spec['side_ab'], prev.SOURCE, spec['seed'], spec['id'])
    forks = prev.find_forks(engines, referee, spec, g)
    save(path,dict(game=g, nominations=forks, worker_seconds=time.monotonic()-t))


def parallel(initializer, fn, items):
    if not items:
        return
    if not set(CORES)<=os.sched_getaffinity(0) or len({
        Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read_text() for c in CORES
    }) != len(CORES):
        raise ValueError('need the reserved physical cores')
    ctx = get_context('spawn')
    queue = ctx.Queue()
    for core in CORES:
        queue.put(core)
    with ProcessPoolExecutor(len(CORES), mp_context=ctx, initializer=initializer, initargs=(queue,)) as pool:
        for _ in pool.map(fn, items):
            pass


def run():
    RUN.mkdir(parents=True,exist_ok=True)
    blocked, old_seeds = exclusions()
    cfg = protocol(blocked, old_seeds)
    specs = cfg['suites']['source']
    parallel(start_worker, generate, [s for s in specs if not (RUN/f"source-{s['seed']}.json").exists()])
    rows, receipts, excluded = [], [], []
    total = 0.
    with closing(prev.Player(str(prev.SNAP/'chushogi-gen'),'')) as ref:
        ref.cmd('rules lishogi','ok')
        for spec in specs:
            data = prev.load(RUN/f"source-{spec['seed']}.json")
            g = data['game']
            if (g['seed'],g['moves'][:10],g['work'],g['side_a']) != (spec['seed'],spec['moves'],list(prev.SOURCE),spec['side_ab']):
                raise ValueError('wrong source game')
            prev.replay(g,ref)
            total += data['worker_seconds']
            receipts.append(data)
            for pick in data['nominations']:
                row = pick['fork']
                if row is None:
                    continue
                key = study.ident(row)
                assert row['moves']==g['moves'][:row['ply']] and g['moves'][row['ply']]==row['children'][row['played_by']]['move']
                inputs = [sibling.input_key(c['sfen']) for c in [row, *row['children']]]
                if blocked.intersection(inputs) or len(set(inputs))!=3:
                    excluded.append(key)
                    continue
                blocked.update(inputs)
                rows.append(dict(row, id=key))
    study.archive(OUT/'test-plan.json.gz', rows)
    study.archive(OUT/'source-games.json.gz', receipts)
    manifest(OUT/'freeze',dict(protocol=sha(OUT/'config.json'), plan=sha(OUT/'test-plan.json.gz'),
        sources=sha(OUT/'source-games.json.gz'), excluded=excluded, positions=len(rows),
        source_games=len(receipts), contributing_games=len({r['seed'] for r in rows}), worker_hours=total/3600))
    print('Frozen test positions:',len(rows),flush=True)


if __name__ == '__main__':
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'source.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
