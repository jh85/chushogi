"""Controlled signed NNUE width × residual cap experiment on frozen 642 sibling labels."""
from contextlib import ExitStack
import fcntl
from itertools import combinations, product
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import sibling_fit642 as fit
from common import manifest, revision, save, sha

task = fit.task
ROOT = task.ROOT
OUT = ROOT / 'research/results/width-cap642'
RUN = ROOT / 'research/runs/width-cap642'
CHAMP = task.OUT / 'training/value-ranking.nnue'
SEEDS = (1234200, 1234201, 1234202)
CELLS = tuple(product((16, 64), (1, 2)))
FIRST_OPENING = 1244200
MATCH_PAIRS = 400
BOOTSTRAP_SEED = 1254200
BASE_BUDGET = 182


def model_id(width, cap, seed):
    return f'w{width}-cap{cap}-s{seed}'


def header(width):
    if width == 16:
        return b'CHUNN001'
    if width == 64:
        return b'CHUNN003' + struct.pack('<5H', 1, 64, fit.FEATURES, 256, 128)
    raise ValueError('unsupported width')


def read_net(path, width):
    data = path.read_bytes()
    prefix = header(width)
    if not data.startswith(prefix):
        raise ValueError(f'bad header in {path}')
    return np.frombuffer(data[len(prefix):], dtype='<i2').reshape(fit.FEATURES + 1, width)


@torch.no_grad()
def project(head, radius):
    """Euclidean projection of the residual readout onto an L1 ball."""
    if head.abs().sum().item() <= radius:
        return False
    magnitudes = head.abs().sort(descending=True).values
    thresholds = (magnitudes.cumsum(0) - radius) / torch.arange(1, len(head) + 1)
    theta = thresholds[magnitudes > thresholds][-1]
    head.copy_(head.sign() * (head.abs() - theta).clamp_min(0))
    return True


def integer_head(head, budget):
    units = head.detach().numpy().astype(np.float64) * 128
    if not np.isfinite(units).all() or np.abs(units).sum() > budget + .001:
        raise ValueError('continuous residual cap exceeded')
    rounded = np.rint(np.abs(units)).astype(np.int64)
    excess = int(rounded.sum() - budget)
    if excess > 0:
        # Give back the units with the largest positive rounding error.
        order = np.argsort(-(rounded - np.abs(units)), kind='stable')
        rounded[order[:excess]] -= 1
    if rounded.min() < 0 or rounded.sum() > budget:
        raise ValueError('integer residual cap exceeded')
    return (rounded * np.sign(units)).astype('<i2')


def train(data, material, original, width, cap, seed, temperature):
    name = model_id(width, cap, seed)
    path = OUT / (name + '.nnue')
    checkpoint = RUN / (name + '.pt')
    ids, targets, mask = data
    start = time.monotonic()
    initial = np.zeros((fit.FEATURES + 1, width - 1), dtype=np.float32)
    initial[1:, :15] = original[:-1, 1:] / 256.
    if width > 16:
        rng = np.random.default_rng(seed)
        initial[1:, 15:] = rng.integers(-8, 9, size=(fit.FEATURES, width-16)) / 256.
    table = torch.nn.Parameter(torch.from_numpy(initial))
    head = torch.nn.Parameter(torch.zeros(width-1))
    with torch.no_grad():
        head[:15].copy_(torch.from_numpy(original[-1, 1:].astype(np.float32)) / 128)
    opt = torch.optim.Adam([table, head], lr=fit.LR)
    budget = BASE_BUDGET * cap
    epoch0, elapsed, projections = 0, 0., 0
    if checkpoint.exists():
        ck = torch.load(checkpoint, weights_only=True, map_location='cpu')
        with torch.no_grad():
            table.copy_(ck['table'])
            head.copy_(ck['head'])
        opt.load_state_dict(ck['optimizer'])
        epoch0, elapsed, projections = ck['epoch'], ck['seconds'], ck['projections']
    left, right = zip(*fit.PAIRS)
    for epoch in range(epoch0, fit.EPOCHS):
        order = np.random.default_rng([seed, epoch]).permutation(len(ids))
        for i in range(0, len(ids), fit.BATCH):
            batch = order[i:i + fit.BATCH]
            x, y, active = ids[batch], targets[batch], mask[batch]
            if not active.any():
                continue
            hidden = (table[x.abs()] * x.sign().unsqueeze(-1)).sum(-2).clamp(-1, 1)
            cp = material[batch] - 100 * (hidden @ head)
            value = F.binary_cross_entropy_with_logits(cp[active]/temperature, y[:, :, 1][active])
            gaps = y[:, left] - y[:, right]
            low, high = gaps.unbind(-1)
            weight = (active[:, left] & active[:, right]) * (low.abs()/.01).clamp(max=1)
            weight = weight * torch.where(low * high > 0, 1., .25) * (high != 0)
            rank = F.softplus(-high.sign() * (cp[:, left]-cp[:, right])/100)
            loss = value + fit.PAIR_WEIGHT * (rank*weight).sum() / weight.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            projections += project(head, budget / 128)
        tmp = checkpoint.with_suffix('.tmp')
        torch.save(dict(epoch=epoch+1, table=table.detach(), head=head.detach(), optimizer=opt.state_dict(),
                        seconds=elapsed+time.monotonic()-start, projections=projections), tmp)
        tmp.replace(checkpoint)
    result = np.empty((fit.FEATURES + 1, width), dtype='<i2')
    result[:, 0] = original[:, 0]
    rows = np.rint(256 * table.detach().numpy()[1:])
    if not np.isfinite(rows).all() or rows.min() < -32768 or rows.max() > 32767:
        raise ValueError('unrepresentable feature weight')
    result[:-1, 1:] = rows.astype('<i2')
    result[-1, 1:] = integer_head(head, budget)
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(header(width) + result.tobytes())
    tmp.replace(path)
    if not np.array_equal(read_net(path, width), result):
        raise ValueError('export did not round-trip')
    return dict(seconds=torch.load(checkpoint, weights_only=True)['seconds'], projections=projections)


def measure(path, width, cap, rows, temperature):
    net = read_net(path, width).astype(np.int64)
    base = read_net(task.pilot.NET, 16)
    norm = int(np.abs(net[-1, 1:]).sum())
    if not np.array_equal(net[:, 0], base[:, 0]) or norm > BASE_BUDGET * cap:
        raise ValueError('export changed the material channel or violated cap')
    subprocess.run([sys.executable, 'tests/ab_export_test.py', path], check=True)
    subprocess.run(['./ab-tests', path], check=True)
    games = sorted({r['seed'] for r in rows})
    idx = {s:i for i,s in enumerate(games)}
    counts = np.zeros((len(games), 2))
    errors, residuals = [], []
    with ExitStack() as stack:
        engine = fit.ab_player(stack, str(path))
        for row in rows:
            siblings = []
            for c in row['children']:
                if not fit.ordinary(c):
                    continue
                cp = -fit.static(engine, c['sfen'])
                if cp != fit.integer_cp(net, c['sfen']):
                    raise ValueError(f'export parity failure in {path}')
                ids = np.array(fit.features(c['sfen']))
                acc = (net[np.abs(ids)-1, 1:] * np.sign(ids)[:, None]).sum(axis=0).clip(-256, 256)
                residuals.append(abs(float(acc @ net[-1, 1:]) * 100 / 32768))
                prob = 1 / (1 + np.exp(-np.clip(cp/temperature, -60, 60)))
                errors.append(abs(prob-c['labels']['256']['points']))
                siblings.append((cp, c['labels']))
            for (a, la), (b, lb) in combinations(siblings, 2):
                low, high = (la[k]['points']-lb[k]['points'] for k in ('64', '256'))
                if abs(low) >= .01 and high != 0:
                    counts[idx[row['seed']]] += [(1 + np.sign(high*(a-b)))/2, 1]
    credit, pairs = counts.sum(axis=0)
    if (len(errors), int(pairs)) != (1069, 463):
        raise ValueError('wrong validation population')
    return (dict(sha256=sha(path), agreement=credit/pairs, mae=float(np.mean(errors)),
                 ranked_pairs=int(pairs), children=len(errors), bytes=path.stat().st_size,
                 permitted_cap_cp=100*BASE_BUDGET*cap/128, realized_cap_cp=100*norm/128,
                 residual_mean_abs_cp=float(np.mean(residuals)), residual_max_abs_cp=max(residuals),
                 nonzero_residual_outputs=int(np.count_nonzero(net[-1, 1:]))), counts)


def summarize(metrics, observations):
    cells = []
    for width, cap in CELLS:
        names = [model_id(width, cap, s) for s in SEEDS]
        cells.append(dict(width=width, cap=cap, agreement=np.mean([metrics[n]['agreement'] for n in names]),
                          mae=np.mean([metrics[n]['mae'] for n in names]),
                          by_seed=[metrics[n]['agreement'] for n in names]))
    def cell_order(c):
        return (-c['agreement'], c['mae'], c['width'], c['cap'])
    selected = min(cells[1:], key=cell_order)
    width, cap = selected['width'], selected['cap']
    median = np.median(selected['by_seed'])
    seed = min(SEEDS, key=lambda s: (abs(metrics[model_id(width,cap,s)]['agreement']-median),
                                     abs(metrics[model_id(width,cap,s)]['mae']-selected['mae']), s))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    denom = observations['incumbent'][:, 1]
    draws = rng.integers(len(denom), size=(10000, len(denom)))
    paired = {}
    for a,b in [((64,1),(16,1)), ((64,2),(16,2)), ((16,2),(16,1)), ((64,2),(64,1))]:
        delta = np.mean([observations[model_id(*a,s)][:,0]-observations[model_id(*b,s)][:,0] for s in SEEDS], axis=0)
        rates = delta[draws].sum(axis=1)/denom[draws].sum(axis=1)
        paired[f'{a[0]}x{a[1]} minus {b[0]}x{b[1]}'] = dict(delta=delta.sum()/denom.sum(),
                                                              game_bootstrap95=np.quantile(rates,[.025,.975]).tolist())
    return dict(cells=cells, best_overall=min(cells,key=cell_order), selected=model_id(width, cap, seed),
                contrasts=paired)


def run():
    os.chdir(ROOT)
    os.sched_setaffinity(0, [4])
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source = task.OUT/'labels.json.gz'
    labels = sha(source)
    if labels != task.pilot.load(task.OUT/'summary.json')['labels_sha256']:
        raise ValueError('label archive changed')
    if sha(CHAMP) != task.pilot.load(task.OUT/'training/summary.json')['models']['value-ranking']['sha256']:
        raise ValueError('incumbent changed')
    prior = task.pilot.load(task.OUT/'training/config.json')
    if sha(task.pilot.NET) != prior['incumbent'] or sha(fit.__file__) != prior['trainer']:
        raise ValueError('prior or objective changed')
    rows = task.read_archive(source)
    groups = [[r for r in rows if r['split']==k] for k in ('train','validation')]
    if [len(g) for g in groups] != [1638,410] or sum(map(len,groups)) != len(rows):
        raise ValueError('unexpected split')
    games = [{r['seed'] for r in g} for g in groups]
    inputs = [{task.input_key(c['sfen']) for r in g for c in [r,*r['children']]} for g in groups]
    if games[0] & games[1] or inputs[0] & inputs[1]:
        raise ValueError('game or feature overlap')
    temperature = fit.calibrate(groups[0])
    original = read_net(task.pilot.NET, 16)
    if np.abs(original[-1,1:].astype(int)).sum() != BASE_BUDGET:
        raise ValueError('base cap changed')
    files = [Path(__file__), Path(fit.__file__), Path(task.__file__), ROOT/'research/train.py',
             ROOT/'research/diagnostics/sibling_scale642.py', ROOT/'research/diagnostics/move_ranking.py',
             ROOT/'chushogi-ab', ROOT/'ab-tests', ROOT/'tests/ab_export_test.py', ROOT/'tests/perft_cases.tsv']
    config = dict(labels=labels, training_games=len(games[0]), validation_games=len(games[1]),
                  train_roots=len(groups[0]), validation_roots=len(groups[1]), rules='lishogi', revision=revision(),
                  files={str(p.relative_to(ROOT)):sha(p) for p in files}, start=sha(task.pilot.NET), incumbent=sha(CHAMP),
                  seeds=list(SEEDS), cells=[list(c) for c in CELLS], epochs=fit.EPOCHS, batch=fit.BATCH, lr=fit.LR,
                  rank_weight=fit.PAIR_WEIGHT, temperature_cp=temperature, base_cap_cp=100*BASE_BUDGET/128,
                  selection='changed cell with highest mean integer agreement, then lowest MAE, width, cap; median agreement seed, then closest to cell mean MAE, then lowest seed',
                  match=dict(pairs=MATCH_PAIRS, first_seed=FIRST_OPENING, ms=250, qdepth=2, advance=2, pvs=False,
                             early_stop=False, bootstrap_seed=BOOTSTRAP_SEED, bootstrap_samples=50000),
                  torch=str(torch.__version__), numpy=np.__version__, train_cpu=4, gpu='none')
    manifest(OUT,config)
    manifest(RUN,config)
    if (OUT/'summary.json').exists():
        report = task.pilot.load(OUT/'summary.json')
        for name, entry in report['models'].items():
            if sha(CHAMP if name=='incumbent' else OUT/(name+'.nnue')) != entry['sha256']:
                raise ValueError('completed model changed')
        print('Verified completed fits and selection:',report['selected'],flush=True)
        return
    data = fit.dataset(groups[0])
    ids = data[0]
    fixed = torch.tensor(np.r_[0,original[:-1,0]].astype(np.float32)/256)
    material = -(fixed[ids.abs()] * ids.sign()).sum(-1).clamp(-128,128) * (float(original[-1,0])*100/128)
    trained = {}
    for width, cap in CELLS:
        for seed in SEEDS:
            name = model_id(width,cap,seed)
            trained[name] = train(data, material, original, width, cap, seed, temperature)
            print('Trained', name, flush=True)
    metrics, observations = {}, {}
    for name, width, cap in [('incumbent',16,1)] + [(model_id(w,c,s), w,c) for w,c in CELLS for s in SEEDS]:
        path = CHAMP if name=='incumbent' else OUT/(name+'.nnue')
        metrics[name], observations[name] = measure(path,width,cap,groups[1],temperature)
        print('Validated',name,flush=True)
    previous = task.pilot.load(task.OUT/'training/summary.json')['models']['value-ranking']
    if abs(metrics['incumbent']['agreement']-previous['agreement']) > 1e-12 or abs(metrics['incumbent']['mae']-previous['value_mae_points']) > 1e-12:
        raise ValueError('failed to reproduce frozen control metrics')
    report = summarize(metrics,observations)
    report.update(models=metrics, training=trained, temperature_cp=temperature)
    save(OUT/'summary.json',report)
    print('Selected',report['selected'],flush=True)


if __name__ == '__main__':
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'fit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
