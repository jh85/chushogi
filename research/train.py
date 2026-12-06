"""Fit the signed, clipped sparse NNUE to nonterminal search values (pawn units)."""
import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
from pathlib import Path

import numpy as np
from common import manifest, save, sha

ROLES = list('pliamvcsftgebrhdoxknq') + ['+' + c for c in 'pliamvcsftgbrhdoxe']
SQUARE_BASE = len(ROLES)
FLAG = SQUARE_BASE + 144 * len(ROLES)
TEMPO = FLAG + 144
FEATURES = TEMPO + 1
SQUARE_ROWS = 144 * len(ROLES)
CLIPS = {width: np.array([128.] + [1.] * (width - 1), dtype=np.float32)
         for width in (16, 64)}


def separate_opponents(active):
    # Negative piece-square IDs denote opponents in the side-to-move view.
    # Feature IDs are one-based. Leave role counts, tempo and lion state alone.
    offset = FEATURES - SQUARE_BASE
    return sorted(row - offset if -FLAG <= row < -SQUARE_BASE
                  else row for row in active)


def features(sfen, feature_set='signed'):
    board, turn, flag, _ = sfen.split()
    # Signed one-based indices. Orient the entire vector to side to move.
    stm = 1 if turn == 'b' else -1
    rows = []
    for y, rank in enumerate(board.split('/')):
        x = 11
        for token in re.findall(r'\d+|\+?[a-zA-Z]', rank):
            if token.isdigit():
                x -= int(token)
                continue
            role = ROLES.index(token.lower())
            color = 1 if token.isupper() else -1
            sq = (y if color == 1 else 11 - y) * 12 + x
            rows.extend((color * stm * (role + 1),
                         color * stm * (SQUARE_BASE + role * 144 + sq + 1)))
            x -= 1
        assert x == -1
    if flag != '-':
        y = ord(flag[-1]) - ord('a')
        sq = (y if stm == 1 else 11 - y) * 12 + int(flag[:-1]) - 1
        rows.append(FLAG + sq + 1)
    rows.append(TEMPO + 1)
    if feature_set == 'color':
        return separate_opponents(rows)
    return sorted(rows)


def read_games(directory, config, seed, feature_set='signed'):
    files = [directory / f'{i}.tsv' for i in range(config['seed'], config['seed'] + config['games'])]
    np.random.default_rng(seed).shuffle(files)
    valid = max(1, len(files) // 5)
    fixed = config.get('source_config', config).get('validation_seeds')
    if fixed is not None:
        valid_ids = set(fixed)
        if not valid_ids or not valid_ids < {int(f.stem) for f in files}:
            raise ValueError('explicit validation split must leave both training and validation games')
        files.sort(key=lambda f: int(f.stem) not in valid_ids)
        valid = len(valid_ids)
    seen = set()
    samples = [[], []]
    digest = hashlib.sha256()
    for game, path in enumerate(files):
        digest.update(path.name.encode() + bytes.fromhex(sha(path)))
        for line in path.read_text().splitlines():
            sfen, raw, target = line.split('\t')
            if abs(int(target)) >= 25000:
                continue
            active = tuple(features(sfen))
            if active in seen:
                continue
            seen.add(active)
            if feature_set == 'color':
                active = separate_opponents(active)
            samples[int(game < valid)].append((active, int(target) / 100, int(raw) / 100))
    def pack(records):
        n = max(len(row[0]) for row in records)
        x = np.zeros((len(records), n), dtype=np.int32)
        for i, row in enumerate(records):
            x[i, :len(row[0])] = row[0]
        return x, np.array([row[1] for row in records], np.float32), np.array([row[2] for row in records])
    return *map(pack, samples), digest.hexdigest()


def forward(x, weights, output):
    # Row zero is the padding vector.
    acc = np.sum(weights[np.abs(x)] * np.sign(x).astype(np.float32)[:, :, None], axis=1)
    clip = CLIPS[len(output)]
    hidden = np.clip(acc, -clip, clip)
    return hidden @ output, hidden, acc


def metrics(data, weights, output):
    x, target, raw = data
    pred = np.concatenate([forward(x[i:i+128], weights, output)[0] for i in range(0, len(x), 128)])
    return dict(samples=len(x), mae=float(np.mean(np.abs(pred-target))),
                handcrafted_mae=float(np.mean(np.abs(raw-target))))


def export(path, weights, output, feature_set='signed'):
    w = np.rint(weights * 256).clip(-32768, 32767).astype('<i2')
    o = np.rint(output * 128).clip(-32768, 32767).astype('<i2')
    tmp = path.with_suffix('.tmp')
    header = b'CHUNN001'
    width = len(output)
    if width == 64 or feature_set == 'color':
        layout = 2 if feature_set == 'color' else 1
        header = (b'CHUNN003' if width == 64 else b'CHUNN002') + struct.pack(
            '<5H', layout, width, len(w) - 1, 256, 128)
    tmp.write_bytes(header + w[1:].tobytes() + o.tobytes())
    tmp.replace(path)
    return w.astype(np.float32) / 256, o.astype(np.float32) / 128


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--seed', type=int, default=37)
    p.add_argument('--split-seed', type=int, help='shuffle games for the train/validation split (default: --seed)')
    p.add_argument('--features', choices=['signed', 'color'], default='signed')
    p.add_argument('--width', type=int, choices=CLIPS, default=16)
    p.add_argument('--lr', type=float, default=.001)
    a = p.parse_args()
    if not np.isfinite(a.lr) or a.lr <= 0 or a.epochs < 1:
        p.error('learning rate and epoch count must be positive')
    config = json.loads((a.data / 'config.json').read_text())
    split_seed = a.seed if a.split_seed is None else a.split_seed
    train, valid, digest = read_games(a.data, config, split_seed, a.features)
    manifest(a.out, dict(data=digest, generation=config, seed=a.seed, split_seed=split_seed, optimizer='Adam', lr=a.lr,
                         batch=64, numpy=np.__version__, trainer=sha(__file__), features=a.features,
                         width=a.width, row_scale=256, output_scale=128))
    rng = np.random.default_rng(a.seed)
    w = rng.normal(0, .022, (TEMPO + 2, a.width)).astype(np.float32)
    w[0] = 0
    w[:, 0] = 0
    material = np.fromstring(subprocess.check_output(['./ab-lab', 'material'], text=True), sep=' ')
    w[1:1+len(material), 0] = material / 400
    if a.features == 'color':
        # Both banks begin with identical weights. Splitting the rows then
        # lets the optimizer learn independent positional effects.
        w = np.concatenate((w, w[1+SQUARE_BASE:1+FLAG]))
    o = np.ones(a.width, np.float32) * .12
    distilling = config.get('target_kind') == 'az_wdl_value'
    o[0] = 0 if distilling else 4
    m, v = np.zeros_like(w), np.zeros_like(w)
    mo, vo = np.zeros_like(o), np.zeros_like(o)
    epoch, step, best = 0, 0, np.inf
    curve = []
    path = a.out / 'last.npz'
    best_w, best_o = w.copy(), o.copy()
    if path.exists():
        with np.load(path) as ck:
            w, o, m, v, mo, vo, best_w, best_o = (ck[k] for k in ('w','o','m','v','mo','vo','best_w','best_o'))
            epoch, step, best = int(ck['epoch']), int(ck['step']), float(ck['best'])
            curve = ck['curve'].tolist() if 'curve' in ck else []
    x, y, _ = train
    for ep in range(epoch, a.epochs):
        order = np.random.default_rng(a.seed + ep + 1).permutation(len(x))
        for i in range(0, len(order), 64):
            idx = order[i:i+64]
            batch = x[idx]
            pred, h, acc = forward(batch, w, o)
            # Huber derivative in pawn units.
            d = np.clip(pred - y[idx], -3, 3) / len(idx)
            dh = (d[:, None] * o) * (np.abs(acc) < CLIPS[a.width])
            dw = np.zeros_like(w)
            np.add.at(dw, np.abs(batch), np.sign(batch)[:, :, None] * dh[:, None, :])
            step += 1
            for param, grad, mean, var in ((w,dw,m,v), (o,h.T @ d,mo,vo)):
                mean *= .9
                mean += .1 * grad
                var *= .999
                var += .001 * grad**2
                param -= a.lr * mean / (1 - .9**step) / (np.sqrt(var / (1 - .999**step)) + 1e-8)
        error = metrics(valid, w, o)['mae']
        curve.append([ep+1, error])
        if error < best:
            best, best_w, best_o = error, w.copy(), o.copy()
        with path.with_suffix('.tmp').open('wb') as f:
            np.savez(f, w=w, o=o, m=m, v=v, mo=mo, vo=vo, best_w=best_w, best_o=best_o,
                     epoch=ep+1, step=step, best=best, curve=curve)
        os.replace(path.with_suffix('.tmp'), path)
    quant = export(a.out / 'best.nnue', best_w, best_o, a.features)
    report = dict(validation=metrics(valid, *quant), train=metrics(train, *quant), float_mae=best,
                  network=sha(a.out / 'best.nnue'), validation_curve=curve)
    if distilling:
        for split in (report['train'], report['validation']):
            # The handcrafted score uses a different scale from the WDL target.
            del split['handcrafted_mae']
            split['expected_score_mae'] = split['mae'] * 100 / (2 * config['cp_scale'])
    save(a.out / 'metrics.json', report)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
