"""Run a controlled Adam learning-rate change for the eight-unit NNUE mixer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

import nonlinear_fit642 as base
import nonlinear_match642 as match
from common import manifest, revision, save, sha

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'diagnostics'))
from nonlinear_influence642 import float_saturation

NAME = 'nonlinear-rate642'
RUN = base.ROOT / 'research/runs' / NAME
OUT = base.ROOT / 'research/results' / NAME
SEEDS = tuple(base.SEEDS)
CORES = (3, 4, 5, 6)
SLOW_RATE = 0.0002
OBSERVE = (0, 1, 4, 8, 16, 32)


def tag(seed, replay=False):
    return ('replay' if replay else 'slow') + '-' + str(seed)


def protocol():
    old = base.read(base.OUT / 'config.json')
    training = base.fit.OUT / 'fit/config.json'
    match_cfg = base.read(match.RESULTS / 'config.json')
    if old != base.protocol() or old['training_protocol'] != sha(training):
        raise ValueError('Frozen training protocol changed')
    if base.read(training)['learning_rate'] != 0.002:
        raise ValueError('Unexpected original rate')
    controls = {}
    for seed in SEEDS:
        receipt = base.OUT / (base.train.name(base.WIDTH, seed) + '.json')
        net = match.SNAP / match_cfg['networks']['nonlinear'][str(seed)]
        digest = sha(net)
        if digest != base.read(receipt)['network'] or digest != match_cfg['files'][net.name]:
            raise ValueError('Frozen control differs')
        controls[seed] = {'receipt': sha(receipt), 'network': digest}
    binaries = {n: sha(match.SNAP / n) for n in ('chushogi-ab', 'ab-tests')}
    if any(match_cfg['files'][n] != h for n, h in binaries.items()):
        raise ValueError('Frozen grading binaries changed')
    return dict(driver=sha(__file__), design=sha(Path(__file__).with_name(NAME+'.md')),
                revision=revision(), base_protocol=sha(base.OUT/'config.json'), training=sha(training),
                saturation_code=sha(sys.modules[float_saturation.__module__].__file__),
                original_influence=sha(base.OUT/'influence.json'), native=binaries,
                controls={str(k): v for k, v in controls.items()}, seeds=list(SEEDS), replay_seed=SEEDS[0],
                cores=list(CORES), epochs=base.EPOCH, observations=list(OBSERVE),
                mixer_lr=SLOW_RATE, table_and_readout_lr=0.002, control_lr=0.002,
                ordering_screen_pp=1.0, bootstrap_seed=1784200, bootstrap_samples=10000)


def worker(seed, replay):
    cfg = base.read(OUT/'config.json')
    if cfg != protocol():
        raise ValueError('Study identity changed')
    study, recipe, original, data, material, val, _, _ = base.fit.prepare()
    if study != base.read(base.fit.OUT/'fit/config.json'):
        raise ValueError('Training or development inputs changed')
    model = base.Mixer(original, seed)
    rate = recipe['learning_rate']
    mixer_rate = rate if replay else cfg['mixer_lr']
    opt = torch.optim.Adam([{'params': [model.table, model.output]},
                            {'params': [model.mixing, model.bias], 'lr': mixer_rate}], lr=rate)
    label = tag(seed, replay)
    ckpath = RUN / (label + '.pt')
    protocol_sha = sha(OUT/'config.json')
    identity = (label, protocol_sha)
    curve = {}
    epoch = 0
    seconds = 0.
    if ckpath.exists():
        ck = torch.load(ckpath, weights_only=True, map_location='cpu')
        if ck['identity'] != identity:
            raise ValueError('Incompatible checkpoint')
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        epoch, seconds, curve = ck['epoch'], ck['seconds'], ck['curve']
    if [g['lr'] for g in opt.param_groups] != [rate, mixer_rate]:
        raise ValueError('Incompatible optimizer parameter groups')
    if epoch == 0:
        curve[0] = float_saturation(model, val)
    for index in range(epoch, base.EPOCH):
        start = time.monotonic()
        order = np.random.default_rng([seed, index]).permutation(len(material))
        for i in range(0, len(order), recipe['batch_roots']):
            ix = order[i:i+recipe['batch_roots']]
            ids, targets, active = (t[ix] for t in data)
            if not active.any():
                continue
            bce, rank, weight = base.objective(model(ids, material[ix]), targets, active, recipe)
            loss = bce.mean() + recipe['ranking_weight'] * rank.sum() / weight.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            base.audit.rescale(model.output, recipe['cap_cp']/100)
        seconds += time.monotonic() - start
        epoch = index + 1
        if epoch in OBSERVE:
            curve[epoch] = float_saturation(model, val)
        tmp = ckpath.with_suffix('.tmp')
        torch.save(dict(identity=identity, model=model.state_dict(), optimizer=opt.state_dict(),
                        epoch=epoch, seconds=seconds, curve=curve), tmp)
        tmp.replace(ckpath)
        print(label, epoch, round(seconds, 1), flush=True)
    net = RUN / (label + '.nnue')
    base.export(model, original, net)
    if replay and sha(net) != cfg['controls'][str(seed)]['network']:
        raise ValueError('Equal-rate replay differs from frozen export')
    save(OUT / (label + '.json'), dict(seed=seed, replay=replay, protocol=protocol_sha, epoch=epoch,
         fit_seconds=seconds, network=sha(net), checkpoint=sha(ckpath), curve=curve))


def dispatch(job):
    seed, replay, core = job
    label = tag(seed, replay)
    args = [sys.executable, '-u', str(Path(__file__).resolve()), '--worker', str(seed)]
    if replay:
        args.append('--replay')
    with (RUN / (label + '.log')).open('a') as log:
        subprocess.run(['taskset', '-c', str(core), *args], cwd=base.ROOT, stdout=log,
                       stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=int, choices=SEEDS)
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    if args.replay and args.worker != SEEDS[0]:
        parser.error('The registered replay uses the first seed')
    if args.worker is not None:
        worker(args.worker, args.replay)
        return
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN/'fit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest(OUT, protocol())
        jobs = [(s, False, c) for s, c in zip(SEEDS, CORES[:3], strict=True)]
        jobs.append((SEEDS[0], True, CORES[3]))
        with ThreadPoolExecutor(len(jobs)) as pool:
            list(pool.map(dispatch, jobs))


if __name__ == '__main__':
    main()
