"""Train a configurable two-layer wide NNUE on the sealed 742 label corpus.

This is an architecture and training-tool pilot. The source data are the frozen
scale742 train/development partitions; final strength claims need a new teacher
corpus and independent match.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import struct
import time

import numpy as np
import torch
import torch.nn.functional as F

import scale742_fit as source
from common import manifest, save, sha

base, data = source.base, source.data
OUT = data.ROOT / 'research/results/wide-stack742'
RUN = data.ROOT / 'research/runs/wide-stack742'
BUILD = RUN / 'build'
SEEDS = (1234200, 1234201, 1234202)
FT = 1024
MIX_SCALE = 1024
ROW_SCALE = 256
OUTPUT_SCALE = 2048


class StackedNNUE(torch.nn.Module):
    """Incremental sparse FT followed by two trainable clipped layers."""
    def __init__(self, original, seed, first=32, second=32):
        super().__init__()
        self.first, self.second = first, second
        rng = np.random.default_rng(seed)
        rows = base.train.base.fit.FEATURES
        table = np.zeros((rows + 1, FT - 1), dtype=np.float32)
        table[1:, :15] = original[:-1, 1:] / 256.0
        table[1:, 15:] = rng.integers(-8, 9, size=(rows, FT - 16)) / 256.0
        self.table = torch.nn.Parameter(torch.from_numpy(table))

        # Start from the known 16-unit evaluator, then learn additional paths.
        w1 = (rng.uniform(-1, 1, size=(first, FT - 1)).astype(np.float32)
              / np.float32(np.sqrt(FT - 1)))
        b1 = np.full(first, .5, dtype=np.float32)
        out = np.zeros(second, dtype=np.float32)
        old_head = original[-1, 1:].astype(np.float32) / 128.0
        mass = float(np.abs(old_head).sum())
        if mass:
            w1[0] = 0
            w1[0, :15] = old_head / (2 * mass)
            out[0] = mass
        w2 = (rng.uniform(-1, 1, size=(second, first)).astype(np.float32)
              / np.float32(np.sqrt(first)))
        b2 = np.full(second, .5, dtype=np.float32)
        # The first path is an identity through the second centered clipped
        # layer: 2 * clip(.5 + x/2, 0, 1) - 1 == x.
        w2[0] = 0
        w2[0, 0] = .5
        self.mix1 = torch.nn.Parameter(torch.from_numpy(w1))
        self.bias1 = torch.nn.Parameter(torch.from_numpy(b1))
        self.mix2 = torch.nn.Parameter(torch.from_numpy(w2))
        self.bias2 = torch.nn.Parameter(torch.from_numpy(b2))
        self.output = torch.nn.Parameter(torch.from_numpy(out))

    def forward(self, ids, material):
        ft = (self.table[ids.abs()] * ids.sign().unsqueeze(-1)).sum(-2).clamp(-1, 1)
        h1 = F.linear(ft, self.mix1, self.bias1).clamp(0, 1) * 2 - 1
        h2 = F.linear(h1, self.mix2, self.bias2).clamp(0, 1) * 2 - 1
        return material - 100 * (h2 @ self.output)


def quantize(tensor, scale):
    x = np.rint(tensor.detach().to('cpu').numpy() * scale)
    if not np.isfinite(x).all() or x.min() < -32768 or x.max() > 32767:
        raise ValueError('quantized parameter is outside int16 range')
    return x.astype('<i2')


def export(model, original, path):
    first, second = model.first, model.second
    rows = base.train.base.fit.FEATURES
    header = b'CHUNN007' + struct.pack('<8H', 1, FT, rows, ROW_SCALE,
                                      OUTPUT_SCALE, first, second, MIX_SCALE)
    table = np.column_stack((original[:-1, 0], quantize(model.table[1:], ROW_SCALE))).astype('<i2')
    material = np.array([int(original[-1, 0]) * (OUTPUT_SCALE // 128)], dtype='<i2')
    payload = (header + table.tobytes() + material.tobytes()
               + quantize(model.mix1, MIX_SCALE).tobytes()
               + quantize(model.bias1, 256).tobytes()
               + quantize(model.mix2, MIX_SCALE).tobytes()
               + quantize(model.bias2, 256).tobytes()
               + base.train.fine.residual_weights(model.output.detach().cpu().numpy()).tobytes())
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(payload)
    tmp.replace(path)


def compile_native():
    BUILD.mkdir(parents=True, exist_ok=True)
    sources = ['src/types.cpp', 'src/position.cpp', 'src/sfen.cpp', 'src/usi.cpp',
               'src/movegen.cpp', 'src/status.cpp', 'src/ab/state.cpp',
               'src/ab/search.cpp', 'src/ab/solve.cpp']
    flags = ['-O2', '-std=c++17', '-Wall', '-Wextra', f'-DCHU_NNUE_WIDE_WIDTH={FT}']
    for name, extra in [('chushogi-ab', ['-pthread', 'src/ab/main.cpp']),
                        ('ab-tests', ['-pthread', '-Isrc', 'tests/ab_test.cpp'])]:
        subprocess.run(['g++', *flags, *extra[:(1 if name == 'chushogi-ab' else 2)],
                        '-o', str(BUILD / name), *sources, extra[-1]],
                       cwd=data.ROOT, check=True)


def native_scores(path, rows):
    commands = ['setoption name EvalFile value ' + str(path)]
    for row in rows:
        for child in row['children']:
            commands.extend(('position sfen ' + child['sfen'], 'eval'))
    output = subprocess.check_output([str(BUILD / 'chushogi-ab')],
                                     input='\n'.join(commands + ['quit', '']),
                                     text=True, cwd=data.ROOT)
    lines = [line for line in output.splitlines() if line.startswith('eval ')]
    if len(lines) != 3 * len(rows):
        raise ValueError('native evaluation did not score every held-out child')
    return -np.asarray([int(line.split()[1]) for line in lines], dtype=np.int32).reshape(-1, 3)


def identity(args):
    return dict(driver=sha(__file__), source_config=sha(data.OUT / 'config.json'),
        source_data=sha(data.OUT / 'full.json.gz'), development=sha(data.OUT / 'development.json.gz'),
        teacher=data.TEACHER, rules='lishogi', features='signed-piece-square',
        architecture=dict(ft=FT, first=args.first, second=args.second, activation='centered-clipped-relu'),
        optimizer='Adam', learning_rate=args.lr, mixer_learning_rate=args.mixer_lr,
        updates=args.updates, batch_roots=args.batch, seeds=list(args.seeds),
        device=args.device, torch=str(torch.__version__), numpy=np.__version__,
        row_scale=ROW_SCALE, output_scale=OUTPUT_SCALE, mixer_scale=MIX_SCALE,
        cap_cp=284.375)


def fit(seed, args, cfg, out, run):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available()
                          else ('cpu' if args.device == 'auto' else args.device))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but this PyTorch build has no CUDA support')
    rows = source.load_rows('full')
    original = base.train.base.read_net(data.pilot.NET, 16)
    tensors = tuple(t.to(device) for t in source.tensors(rows, original))
    model = StackedNNUE(original, seed, args.first, args.second).to(device)
    optimizer = torch.optim.Adam([
        {'params': [model.table, model.output], 'lr': args.lr},
        {'params': [model.mix1, model.bias1, model.mix2, model.bias2], 'lr': args.mixer_lr},
    ])
    folder = run / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    last = folder / 'last.pt'
    tag = dict(protocol=sha(out / 'config.json'), seed=seed, first=args.first, second=args.second)
    step, seconds = 0, 0.0
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=True)
        if ck['identity'] != tag:
            raise ValueError(f'incompatible resume checkpoint: {last}')
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        step, seconds = ck['step'], ck['seconds']
    ids, y, active, material = tensors
    if not step:
        # Assert the widened model starts at the inherited narrow evaluator on
        # a deterministic minibatch before any optimizer update.
        with torch.no_grad():
            narrow = base.Mixer(original, seed).to(device)
            a = model(ids[:8], material[:8])
            b = narrow(ids[:8], material[:8])
            if not torch.allclose(a, b, atol=1e-3, rtol=1e-5):
                raise ValueError('wide model does not preserve the inherited evaluator at initialization')
    if step > args.updates:
        raise ValueError('checkpoint is later than the requested update endpoint')
    def batches(start, stop):
        n, batch = len(rows), args.batch
        cache = {}
        for update in range(start, stop):
            epoch, offset = divmod(update * batch, n)
            if epoch not in cache:
                cache[epoch] = np.random.default_rng([seed, epoch]).permutation(n)
            ix = cache[epoch][offset:offset + batch]
            if len(ix) < batch:
                if epoch + 1 not in cache:
                    cache[epoch + 1] = np.random.default_rng([seed, epoch + 1]).permutation(n)
                ix = np.concatenate((ix, cache[epoch + 1][:batch - len(ix)]))
            if len(cache) > 2:
                del cache[min(cache)]
            yield ix
    for ix in batches(step, args.updates):
        start = time.monotonic()
        ix = torch.as_tensor(ix, dtype=torch.long, device=device)
        bce, rank, weight = base.objective(model(ids[ix], material[ix]), y[ix], active[ix], cfg)
        loss = bce.mean() + cfg['ranking_weight'] * rank.sum() / weight.sum().clamp(min=1)
        if not torch.isfinite(loss):
            raise ValueError('nonfinite training loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        base.audit.rescale(model.output, cfg['cap_cp'] / 100)
        seconds += time.monotonic() - start
        step += 1
        if step % 128 == 0 or step == args.updates:
            tmp = last.with_suffix('.tmp')
            torch.save(dict(identity=tag, step=step, seconds=seconds,
                            model=model.state_dict(), optimizer=optimizer.state_dict()), tmp)
            tmp.replace(last)
            print(f'{seed} {step}/{args.updates} {seconds:.1f}s {device}', flush=True)
    export(model, original, folder / 'candidate.nnue')
    return folder / 'candidate.nnue', seconds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    fitp = sub.add_parser('fit')
    fitp.add_argument('--ft', type=int, choices=(1024, 2048), default=1024)
    fitp.add_argument('--first', type=int, default=32)
    fitp.add_argument('--second', type=int, default=32)
    fitp.add_argument('--updates', type=int, default=3648)
    fitp.add_argument('--batch', type=int, default=32)
    fitp.add_argument('--lr', type=float, default=.002)
    fitp.add_argument('--mixer-lr', type=float, default=.0002)
    fitp.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    fitp.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    args = p.parse_args()
    global FT
    FT = args.ft
    if min(args.first, args.second, args.updates, args.batch) < 1 or args.first + args.second >= FT:
        p.error('layer widths, updates, and batch must be positive and layer widths must fit the export')
    if not np.isfinite(args.lr) or not np.isfinite(args.mixer_lr) or min(args.lr, args.mixer_lr) <= 0:
        p.error('learning rates must be finite and positive')
    cfg = identity(args)
    recipe = source.read(base.fit.OUT / 'fit/config.json')
    cfg['temperature_cp'] = recipe['temperature_cp']
    cfg['ranking_weight'] = recipe['ranking_weight']
    cfg['cap_cp'] = recipe['cap_cp']
    run_name = f'{args.first}x{args.second}-u{args.updates}' if FT == 1024 else f'ft{FT}-{args.first}x{args.second}-u{args.updates}'
    out, run = OUT / run_name, RUN / run_name
    # Preserve resumability of the first FT=2048 run: its frozen manifest used
    # the module-default seed list even though the execution receipt records the
    # explicit CLI seeds. Accept only that exact archived-driver configuration.
    config_path, execution_path = out/'config.json', out/'execution.json'
    if config_path.exists() and execution_path.exists():
        previous = json.loads(config_path.read_text())
        execution = json.loads(execution_path.read_text())
        expected = dict(cfg, driver=previous['driver'], seeds=list(SEEDS))
        if previous != cfg:
            if (execution.get('actual_seeds') != args.seeds
                    or execution.get('driver_sha256') != previous['driver']
                    or previous != expected):
                raise ValueError('existing fit manifest differs from requested recipe')
            cfg = previous
    manifest(out, cfg)
    compile_native()
    for seed in args.seeds:
        path, elapsed = fit(seed, args, cfg, out, run)
        # C++ checks the serialized network, arithmetic bounds, fixtures,
        # incremental updates, and search using the exact experimental binary.
        subprocess.run([str(BUILD / 'ab-tests'), str(path)], cwd=data.ROOT, check=True)
        dev = source.load_rows('development')
        scores = native_scores(path, dev)
        # Use the scale742 grader: the older static_metrics helper has a
        # hard-coded 4,500-child validation population from the 642 corpus.
        metrics = source.grade.counts(dev, scores, cfg['temperature_cp'])
        save(out / f'{seed}.json', dict(protocol=sha(out / 'config.json'), seed=seed,
             architecture=cfg['architecture'], updates=args.updates, fit_seconds=elapsed,
             network=sha(path), development=metrics))
        print(f'validated {path} in {elapsed:.1f}s; sha256={sha(path)}', flush=True)


if __name__ == '__main__':
    main()
