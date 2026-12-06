"""Fit two capped residuals on the same ordinary children and evaluate their integer exports."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import itertools
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import sibling_train642 as task
from common import manifest, save, sha
from sibling_scale642 import ordinary
from train import FEATURES, features
from move_ranking import ab_player, static

SEED = 1164200
EPOCHS = 16
BATCH = 32
LR = .002
PAIR_WEIGHT = .1
ARMS = ('value', 'value-ranking')
PAIRS = ((0, 1), (0, 2), (1, 2))


def matrix(path):
    data = path.read_bytes()
    if data[:8] != b'CHUNN001':
        raise ValueError('expected signed 16-unit export')
    return np.frombuffer(data[8:], dtype='<i2').reshape(FEATURES + 1, 16)


def atomic_model(path, model):
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(b'CHUNN001' + model.astype('<i2').tobytes())
    tmp.replace(path)


def dataset(rows):
    siblings, targets, mask = [], [], []
    for row in rows:
        siblings.append([features(c['sfen']) for c in row['children']])
        targets.append([[c['labels'][k]['points'] for k in ('64','256')] for c in row['children']])
        mask.append([ordinary(c) for c in row['children']])
    length = max(len(child) for group in siblings for child in group)
    ids = torch.zeros((len(rows), 3, length), dtype=torch.int64)
    for i, group in enumerate(siblings):
        for j, child in enumerate(group):
            ids[i,j,:len(child)] = torch.tensor(child)
    return ids, torch.tensor(targets, dtype=torch.float32), torch.tensor(mask)


def calibrate(rows):
    # Fit the temperature of the incumbent's signed cp score by BCE on training games.
    children = [c for r in rows for c in r['children'] if ordinary(c)]
    cp = np.array([c['incumbent_static_cp'] for c in children])
    points = np.array([c['labels']['256']['points'] for c in children])
    low, high = 1/20000, 1/50
    for _ in range(64):
        beta = (low+high)/2
        prob = 1 / (1 + np.exp(-np.clip(beta*cp, -60, 60)))
        if np.dot(cp, prob-points) > 0:
            high = beta
        else:
            low = beta
    return 2/(low+high)


def fit(arm, rows, out, scratch, scale):
    start = time.monotonic()
    ids, targets, mask = dataset(rows)
    original = matrix(task.pilot.NET)
    weights = torch.tensor(original[:-1].astype(np.float32) / 256)
    weights = torch.cat((torch.zeros(1, 16), weights))
    head = torch.tensor(original[-1].astype(np.float32) * (100/128))
    material = -(weights[ids.abs(),0] * ids.sign()).sum(-1).clamp(-128,128) * head[0]
    learn = torch.nn.Parameter(weights[:,1:].contiguous())
    opt = torch.optim.Adam([learn], lr=LR)
    checkpoint = scratch / (arm + '.pt')
    epoch0 = 0
    previous_seconds = 0.
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        with torch.no_grad():
            learn.copy_(saved['learn'])
        opt.load_state_dict(saved['optimizer'])
        epoch0 = saved['epoch']
        previous_seconds = saved.get('fit_seconds', 0.)
    left, right = zip(*PAIRS)
    for epoch in range(epoch0, EPOCHS):
        order = np.random.default_rng(SEED + epoch).permutation(len(ids))
        for batch in (order[i:i+BATCH] for i in range(0,len(order),BATCH)):
            x, y, active = ids[batch], targets[batch], mask[batch]
            if not active.any():
                continue
            hidden = (learn[x.abs()] * x.sign().unsqueeze(-1)).sum(-2).clamp(-1,1)
            cp = material[batch] - hidden @ head[1:]
            loss = F.binary_cross_entropy_with_logits(cp[active]/scale, y[:,:,1][active])
            if arm == 'value-ranking':
                gaps = y[:,left,:] - y[:,right,:]
                low, high = gaps[:,:,0], gaps[:,:,1]
                weight = (active[:,left] & active[:,right]) * (low.abs()/.01).clamp(max=1)
                weight = weight * torch.where(low*high > 0, 1., .25) * (high != 0)
                rank = F.softplus(-high.sign() * (cp[:,left]-cp[:,right])/100)
                loss = loss + PAIR_WEIGHT * (rank * weight).sum() / weight.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        tmp = checkpoint.with_suffix('.tmp')
        torch.save(dict(epoch=epoch+1, learn=learn.detach(), optimizer=opt.state_dict(),
                        fit_seconds=previous_seconds+time.monotonic()-start), tmp)
        tmp.replace(checkpoint)
    result = original.copy()
    result[:-1,1:] = np.rint(256*learn.detach().numpy()[1:]).clip(-32768,32767).astype('<i2')
    path = out / (arm + '.nnue')
    atomic_model(path, result)
    if not np.array_equal(matrix(path)[:,0], original[:,0]) or not np.array_equal(matrix(path)[-1], original[-1]):
        raise ValueError('frozen material or output weights changed')
    print(f'{arm} export {sha(path)}; {time.monotonic()-start:.1f}s this invocation', flush=True)
    return path


def integer_cp(net, sfen):
    ids = np.array(features(sfen))
    acc = (net[np.abs(ids)-1] * np.sign(ids)[:,None]).sum(axis=0)
    acc[0] = acc[0].clip(-32768,32768)
    acc[1:] = acc[1:].clip(-256,256)
    return -int(np.clip(int(100*(acc @ net[-1])/32768), -24000, 24000))


def evaluate(paths, rows, scale):
    games = sorted({r['seed'] for r in rows})
    # Fixed search work on the same held-out positions for every integer export.
    indices = np.linspace(0, len(rows)-1, min(32,len(rows)), dtype=int)
    positions = [rows[i]['sfen'] for i in indices]
    observations = {}
    models = {}
    for name, path in paths.items():
        subprocess.run([sys.executable,'tests/ab_export_test.py',str(path)],check=True)
        subprocess.run(['./ab-tests',str(path)],check=True)
        net = matrix(path).astype(np.int64)
        credit = defaultdict(list)
        errors = []
        with ExitStack() as stack:
            engine = ab_player(stack, str(path))
            for row in rows:
                cs = [c for c in row['children'] if ordinary(c)]
                scores = {}
                for c in cs:
                    cp = -static(engine, c['sfen'])
                    if cp != integer_cp(net, c['sfen']) or (name=='incumbent' and cp!=c['incumbent_static_cp']):
                        raise ValueError('C++ export disagrees with reference or archived incumbent')
                    scores[c['move']] = cp
                    prediction = 1/(1+np.exp(-np.clip(cp/scale,-60,60)))
                    errors.append(abs(prediction-c['labels']['256']['points']))
                for a,b in itertools.combinations(cs,2):
                    low, high = (a['labels'][k]['points']-b['labels'][k]['points'] for k in ('64','256'))
                    if abs(low) < .01 or high == 0:
                        continue
                    product = high * (scores[a['move']]-scores[b['move']])
                    credit[row['seed']].append(1. if product > 0 else .5 if product == 0 else 0.)
            nodes, micros = 0, 0
            for sfen in positions:
                engine.send('position sfen '+sfen)
                engine.ready()
                start = time.perf_counter_ns()
                engine.send('go depth 2')
                _, info = engine.read('bestmove', time.monotonic()+120)
                micros += (time.perf_counter_ns()-start)//1000
                nodes += info['nodes']
        totals = np.array([[sum(credit[g]), len(credit[g])] for g in games])
        if not totals[:,1].sum() or not errors:
            raise ValueError('empty held-out evaluation')
        observations[name] = totals
        models[name] = dict(sha256=sha(path), ordinary_children=len(errors),
                            bench_depth=2, bench_roots=len(positions), bench_nodes=nodes, bench_us=micros,
                            bench_nps=round(nodes*1e6/micros), value_mae_points=float(np.mean(errors)),
                            ranked_pairs=int(totals[:,1].sum()), agreement=float(totals[:,0].sum()/totals[:,1].sum()))
    draws = np.random.default_rng(SEED).integers(len(games),size=(10000,len(games)))
    for name in paths:
        counts = observations[name]
        delta = counts[:,0]-observations['incumbent'][:,0]
        denominator = counts[:,1][draws].sum(axis=1)
        valid = denominator > 0
        rates = delta[draws].sum(axis=1)[valid]/denominator[valid]
        models[name]['agreement_delta_ci95'] = np.quantile(rates,[.025,.975]).tolist()
    selected = max(ARMS, key=lambda n: (models[n]['agreement'], -models[n]['value_mae_points']))
    return dict(models=models, selected=selected, held_out_games=len(games), temperature_cp=scale)


def run(rows, out, scratch, source):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    groups = {s:[r for r in rows if r['split']==s] for s in ('train','validation')}
    sets = [{task.input_key(c['sfen']) for r in group for c in [r,*r['children']]} for group in groups.values()]
    if not sets[0].isdisjoint(sets[1]) or set(r['seed'] for r in groups['train']) & set(r['seed'] for r in groups['validation']):
        raise ValueError('effective features or games overlap across splits')
    scale = calibrate(groups['train'])
    config = dict(labels=source, incumbent=sha(task.pilot.NET), trainer=sha(__file__), seed=SEED,
                  epochs=EPOCHS, batch_roots=BATCH, lr=LR, pair_weight=PAIR_WEIGHT, rank_scale_cp=100,
                  clip_gap_points=.01, disputed_weight=.25, temperature_cp=scale, torch=str(torch.__version__),
                  numpy=np.__version__, ordinary_filter=sha(Path(__file__).parents[1]/'diagnostics/sibling_scale642.py'),
                  groups={s:dict(roots=len(g),games=len({r['seed'] for r in g}),
                                 sources_256=dict(Counter(c['labels']['256']['source'] for r in g for c in r['children'])),
                                 ordinary_children=sum(ordinary(c) for r in g for c in r['children'])) for s,g in groups.items()})
    manifest(out, config)
    manifest(scratch, config)
    if (out/'summary.json').exists():
        report = task.pilot.load(out/'summary.json')
        for arm in ARMS:
            if sha(out/(arm+'.nnue')) != report['models'][arm]['sha256']:
                raise ValueError('completed training export changed')
        return report
    paths = {'incumbent': task.pilot.NET}
    for arm in ARMS:
        paths[arm] = fit(arm, groups['train'], out, scratch, scale)
    report = evaluate(paths, groups['validation'], scale)
    report['fit_seconds'] = {arm:torch.load(scratch/(arm+'.pt'), map_location='cpu', weights_only=True)['fit_seconds']
                             for arm in ARMS}
    save(out/'summary.json', report)
    return report


if __name__ == '__main__':
    import fcntl
    import os
    os.chdir(task.ROOT)
    os.sched_setaffinity(0,[task.CPUS[0]])
    output = task.OUT/'training'
    source = task.OUT/'labels.json.gz'
    digest = sha(source)
    if digest != task.pilot.load(task.OUT/'summary.json')['labels_sha256']:
        raise ValueError('incomplete label archive')
    rows = task.read_archive(source)
    if Counter(r['split'] for r in rows) != {'train':1638, 'validation':410}:
        raise ValueError('unexpected root counts')
    with (task.RUN/'fit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(run(rows, output, task.RUN/'checkpoints', digest), flush=True)
