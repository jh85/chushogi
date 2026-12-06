"""Prior-preserving width-scaled training on quiescence-leaf iteration-842 labels.

Fixes the two training-side failure modes identified in wide (W=1024) signed NNUEs:
  1. Training/search-leaf mismatch: trains on QDepth=6 quiescence leaves labeled by
     the registered iteration-842 teacher from each leaf's side-to-move perspective,
     backing up sibling scores to the common parent with exact sign (-1)^(1 + pv_len).
  2. Wide-channel collapse & prior erasure: replaces unscaled Adam + L1 soft-thresholding
     (width_cap642.project, which erased all 15 pretrained material-prior channels by
     epoch 2 and collapsed 1,008 new channels to ~5 rank-1 survivors) with width-scaled
     parameter groups (h_new lr = lr * 15 / (W - 16), t_new lr = 0.2 * lr, AdamW weight
     decay 1e-2) and proportional L1 rescaling.
"""
import argparse
import gzip
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'research'))

import capped_readout as fine
from train import FEATURES, features

PRIOR_NET = ROOT / 'research/results/material-prior642/candidate.nnue'
TEACHER_SHA256 = 'f362a57b7202ef11aa4410485ec06ee43ac16bc3c8b9766f93eb128472b72994'
SEEDS = (8422560, 8422561, 8422562)
PAIRS = ((0, 1), (0, 2), (1, 2))
BATCH = 32
EPOCHS = 16
LR = 0.002
NEW_TABLE_LR_SCALE = 0.2
WEIGHT_DECAY = 1e-2
PAIR_WEIGHT = 0.1
TEMP = 1703.4628355454809
BASE_CAP_CP = 100.0 * fine.RESIDUAL_BUDGET / fine.OUTPUT_SCALE  # 284.375 cp


def load_prior(path=PRIOR_NET):
    raw = Path(path).read_bytes()
    if raw[:8] != b'CHUNN001':
        raise ValueError(f'expected CHUNN001 prior in {path}')
    return np.frombuffer(raw[8:], dtype='<i2').reshape(FEATURES + 1, 16).copy()


def backup_sign(pv_len):
    """Sign converting a leaf side-to-move score to the parent mover's perspective."""
    return -1 if pv_len % 2 == 0 else 1


def ordinary_labels(labels_dict):
    return all(
        lab['source'] == 'search'
        and not lab['search']['proven_mate']
        and not lab['search']['all_root_moves_lost']
        for lab in labels_dict.values()
    )


def build_tensors(rows, arm, original):
    """Build (ids, y_stm_256, y_mover, active, mat_stm, signs) for arm in ('orig', 'qleaf')."""
    feat_lists, y_stm_256, y_mover, active, signs = [], [], [], [], []
    for row in rows:
        g_feat, g_ys, g_ym, g_act, g_sgn = [], [], [], [], []
        for child in row['children']:
            if arm == 'orig':
                sfen = child['orig_sfen']
                sgn = -1
                labs = child['orig_labels']
                ym64 = labs['64']['points']
                ym256 = labs['256']['points']
                ys256 = 1.0 - ym256
            elif arm == 'qleaf':
                sfen = child['leaf_sfen']
                sgn = int(child['backup_sign'])
                pv_len = int(child['pv_len']) if 'pv_len' in child else len(child.get('pv_moves', []))
                expected = backup_sign(pv_len)
                if sgn != expected:
                    raise ValueError(f'backup_sign mismatch: {sgn} != {expected}')
                labs = child['leaf_labels']
                ym64 = labs['64']['points_mover']
                ym256 = labs['256']['points_mover']
                ys256 = labs['256']['points_stm']
            else:
                raise ValueError(f'unknown arm: {arm}')
            g_feat.append(features(sfen))
            g_ys.append(ys256)
            g_ym.append([ym64, ym256])
            g_act.append(ordinary_labels(labs))
            g_sgn.append(sgn)
        feat_lists.append(g_feat)
        y_stm_256.append(g_ys)
        y_mover.append(g_ym)
        active.append(g_act)
        signs.append(g_sgn)

    max_len = max(len(f) for g in feat_lists for f in g)
    ids = torch.zeros((len(rows), 3, max_len), dtype=torch.int64)
    for i, g in enumerate(feat_lists):
        for j, f in enumerate(g):
            ids[i, j, :len(f)] = torch.tensor(f, dtype=torch.int64)

    fixed = torch.tensor(np.r_[0, original[:-1, 0]].astype(np.float32) / 256.0)
    mat_stm = (fixed[ids.abs()] * ids.sign()).sum(-1).clamp(-128, 128) * (
        float(original[-1, 0]) * 100.0 / 128.0
    )
    return (
        ids,
        torch.tensor(y_stm_256, dtype=torch.float32),
        torch.tensor(y_mover, dtype=torch.float32),
        torch.tensor(active, dtype=torch.bool),
        mat_stm,
        torch.tensor(signs, dtype=torch.float32),
    )


@torch.no_grad()
def rescale_l1_groups(h_old, h_new, radius):
    """Proportionally rescale residual head groups onto the L1 ball without zeroing."""
    norm = h_old.abs().sum().item() + (h_new.abs().sum().item() if h_new is not None else 0.0)
    if norm > radius:
        scale = radius / norm
        h_old.mul_(scale)
        if h_new is not None:
            h_new.mul_(scale)


def export_chunn005(path, table_float, original, head_float, cap_mult=1.0):
    """Export CHUNN005 (row_scale=256, output_scale=2048); uses capped_readout at cap_mult=1."""
    path = Path(path)
    width = table_float.shape[1] + 1
    rounded_t = np.rint(fine.ROW_SCALE * table_float[1:])
    if not np.isfinite(rounded_t).all() or rounded_t.min() < -32768 or rounded_t.max() > 32767:
        raise ValueError('feature table out of int16 range')
    weights = np.column_stack((original[:-1, 0], rounded_t)).astype('<i2')
    if abs(cap_mult - 1.0) < 1e-12:
        return fine.export(path, weights, int(original[-1, 0]), head_float)

    material_q = int(original[-1, 0]) * (fine.OUTPUT_SCALE // 128)
    budget = int(round(fine.RESIDUAL_BUDGET * cap_mult))
    h = np.asarray(head_float, dtype=np.float64)
    units = np.abs(h) * fine.OUTPUT_SCALE
    if not np.isfinite(units).all() or units.sum() > budget + 0.001 * (fine.OUTPUT_SCALE // 128):
        raise ValueError('float readout exceeds residual cap')
    rounded_h = np.rint(units).astype(np.int64)
    if rounded_h.max() > 32767:
        raise ValueError(f'head weight exceeds int16: {rounded_h.max()}')
    excess = int(rounded_h.sum()) - budget
    if excess > 0:
        order = np.argsort(-(rounded_h - units), kind='stable')
        rounded_h[order[:excess]] -= 1
    if rounded_h.min() < 0 or rounded_h.sum() > budget:
        raise ValueError('quantized head violates residual cap')
    head_q = np.empty(width, dtype='<i2')
    head_q[0] = material_q
    head_q[1:] = (np.sign(h) * rounded_h).astype('<i2')
    header = b'CHUNN005' + struct.pack('<5H', 1, width, FEATURES, fine.ROW_SCALE, fine.OUTPUT_SCALE)
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(header + weights.tobytes() + head_q.tobytes())
    tmp.replace(path)
    return head_q


def python_int_stm_scores(path, width, ids_np):
    """Bit-exact Python integer evaluation matching C++ State::eval()."""
    raw = Path(path).read_bytes()
    expected_hdr = b'CHUNN005' + struct.pack('<5H', 1, width, FEATURES, fine.ROW_SCALE, fine.OUTPUT_SCALE)
    if raw[:18] != expected_hdr:
        raise ValueError('unexpected CHUNN005 header')
    matrix = np.frombuffer(raw, dtype='<i2', offset=18).reshape(FEATURES + 1, width)
    head = matrix[-1].astype(np.int64)
    cp = []
    for x in ids_np.reshape(-1, ids_np.shape[-1]):
        act = x[x != 0]
        acc = (matrix[np.abs(act) - 1].astype(np.int32) * np.sign(act)[:, None]).sum(0)
        acc[0] = acc[0].clip(-32768, 32768)
        acc[1:] = acc[1:].clip(-256, 256)
        total = int(acc @ head) * 100
        cp.append(int(np.sign(total)) * min(24000, abs(total) // (fine.ROW_SCALE * fine.OUTPUT_SCALE)))
    return np.array(cp, dtype=np.int32).reshape(ids_np.shape[:2])


def cpp_stm_scores(binary, net_path, sfens):
    cmds = ['setoption name EvalFile value ' + str(net_path)]
    for sfen in sfens:
        cmds.extend(['position sfen ' + sfen, 'eval'])
    out = subprocess.check_output([str(binary)], input='\n'.join(cmds + ['quit', '']), text=True)
    lines = [line for line in out.splitlines() if line.startswith('eval ')]
    if len(lines) != len(sfens):
        raise ValueError(f'expected {len(sfens)} evals, got {len(lines)}')
    return np.array([int(line.split()[1]) for line in lines], dtype=np.int32)


def train_prior_preserving(tensors, original, width, seed, cap_mult=1.0, epochs=EPOCHS, lr=LR):
    """Train a signed CHUNN005 network with prior-preserving width-scaled AdamW + L1 rescale."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ids, y_stm_256, y_mover, active, mat_stm, sgn = tensors

    rng = np.random.default_rng(seed)
    initial = np.zeros((FEATURES + 1, width - 1), dtype=np.float32)
    initial[1:, :15] = original[:-1, 1:] / 256.0
    if width > 16:
        initial[1:, 15:] = rng.integers(-8, 9, size=(FEATURES, width - 16)) / 256.0

    radius = BASE_CAP_CP * cap_mult / 100.0
    t_old = torch.nn.Parameter(torch.from_numpy(initial[:, :15].copy()))
    h_old = torch.nn.Parameter(torch.from_numpy(original[-1, 1:].astype(np.float32) / 128.0))
    if width > 16:
        t_new = torch.nn.Parameter(torch.from_numpy(initial[:, 15:].copy()))
        h_new = torch.nn.Parameter(torch.zeros(width - 16, dtype=torch.float32))
        opt = torch.optim.AdamW([
            {'params': [t_old, h_old], 'lr': lr, 'weight_decay': WEIGHT_DECAY},
            {'params': [t_new], 'lr': lr * NEW_TABLE_LR_SCALE, 'weight_decay': WEIGHT_DECAY},
            {'params': [h_new], 'lr': lr * 15.0 / (width - 16), 'weight_decay': WEIGHT_DECAY},
        ])
    else:
        t_new, h_new = None, None
        opt = torch.optim.AdamW([
            {'params': [t_old, h_old], 'lr': lr, 'weight_decay': WEIGHT_DECAY},
        ])

    left, right = zip(*PAIRS)
    t0 = time.monotonic()
    for epoch in range(epochs):
        order = np.random.default_rng([seed, epoch]).permutation(len(ids))
        for start in range(0, len(ids), BATCH):
            b = order[start:start + BATCH]
            x, ys, ym, act = ids[b], y_stm_256[b], y_mover[b], active[b]
            if not act.any():
                continue
            tb = torch.cat([t_old, t_new], dim=1) if t_new is not None else t_old
            hd = torch.cat([h_old, h_new]) if h_new is not None else h_old
            hidden = (tb[x.abs()] * x.sign().unsqueeze(-1)).sum(-2).clamp(-1, 1)
            cp_stm = mat_stm[b] + 100.0 * (hidden @ hd)
            value = F.binary_cross_entropy_with_logits(cp_stm[act] / TEMP, ys[act])
            cp_mover = sgn[b] * cp_stm
            low, high = (ym[:, left] - ym[:, right]).unbind(-1)
            weight = (act[:, left] & act[:, right]) * (low.abs() / 0.01).clamp(max=1)
            weight = weight * torch.where(low * high > 0, 1.0, 0.25) * (high != 0)
            rank = F.softplus(-high.sign() * (cp_mover[:, left] - cp_mover[:, right]) / 100.0)
            loss = value + PAIR_WEIGHT * (rank * weight).sum() / weight.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            rescale_l1_groups(h_old, h_new, radius)

    fit_sec = time.monotonic() - t0
    with torch.no_grad():
        tb_np = (torch.cat([t_old, t_new], dim=1) if t_new is not None else t_old).detach().numpy()
        hd_np = (torch.cat([h_old, h_new]) if h_new is not None else h_old).detach().numpy()
    return tb_np, hd_np, dict(
        fit_seconds=fit_sec,
        old_l1_cp=float(np.abs(hd_np[:15]).sum() * 100.0),
        new_l1_cp=float(np.abs(hd_np[15:]).sum() * 100.0) if width > 16 else 0.0,
    )


def run_self_test():
    """Verify backup_sign, prior preservation at width 1024, and native CHUNN005 parity."""
    assert backup_sign(0) == -1 and backup_sign(1) == 1 and backup_sign(2) == -1
    original = load_prior()
    fixtures = [line.split('\t')[0] for line in (ROOT / 'tests/perft_cases.tsv').read_text().splitlines()[:12]]
    fake_rows = []
    for i in range(4):
        children = []
        for j in range(3):
            sfen = fixtures[i * 3 + j]
            p = 0.35 + 0.15 * j
            children.append(dict(
                orig_sfen=sfen, leaf_sfen=sfen, pv_len=j % 2, pv_moves=['7i7h'] * (j % 2),
                backup_sign=backup_sign(j % 2),
                orig_labels={'64': {'source': 'search', 'points': p, 'search': {'proven_mate': False, 'all_root_moves_lost': False}},
                             '256': {'source': 'search', 'points': p, 'search': {'proven_mate': False, 'all_root_moves_lost': False}}},
                leaf_labels={'64': {'source': 'search', 'points_stm': p, 'points_mover': p if j % 2 else 1 - p, 'search': {'proven_mate': False, 'all_root_moves_lost': False}},
                             '256': {'source': 'search', 'points_stm': p, 'points_mover': p if j % 2 else 1 - p, 'search': {'proven_mate': False, 'all_root_moves_lost': False}}},
            ))
        fake_rows.append(dict(children=children))

    tensors = build_tensors(fake_rows, 'qleaf', original)
    tb, hd, info = train_prior_preserving(tensors, original, width=1024, seed=SEEDS[0], cap_mult=1.0, epochs=3)
    assert info['old_l1_cp'] > 100.0, f'prior channels collapsed: {info}'
    assert np.count_nonzero(np.abs(hd[:15]) > 1e-4) == 15
    assert np.count_nonzero(np.abs(hd[15:]) > 1e-6) > 900

    # Also test width-16 CHUNN005 export + exact native parity against ./chushogi-ab.
    tb16, hd16, _ = train_prior_preserving(tensors, original, width=16, seed=SEEDS[0], cap_mult=1.0, epochs=2)
    tmp_path = Path('/tmp/qleaf_width842_selftest_w16.nnue')
    try:
        export_chunn005(tmp_path, tb16, original, hd16, cap_mult=1.0)
        py_cp = python_int_stm_scores(tmp_path, 16, tensors[0].numpy()).reshape(-1)
        cpp_cp = cpp_stm_scores(ROOT / 'chushogi-ab', tmp_path, fixtures)
        assert np.array_equal(py_cp, cpp_cp), (py_cp, cpp_cp)
    finally:
        tmp_path.unlink(missing_ok=True)
    print(f'qleaf_width842 self-test passed: w1024 old_l1={info["old_l1_cp"]:.1f}cp new_l1={info["new_l1_cp"]:.1f}cp, exact C++ parity')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true', help='run fast self-test and exit')
    parser.add_argument('--data', type=Path, help='gzipped qleaf label archive')
    parser.add_argument('--out', type=Path, help='output .nnue path')
    parser.add_argument('--arm', choices=('orig', 'qleaf'), default='qleaf')
    parser.add_argument('--width', type=int, choices=(16, 64, 256, 1024, 2048), default=1024)
    parser.add_argument('--seed', type=int, default=SEEDS[0])
    parser.add_argument('--cap-mult', type=float, default=1.0)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--engine', type=Path, help='optional C++ binary to verify 0-cp parity')
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
        return
    if not args.data or not args.out:
        parser.error('--data and --out are required unless --self-test is passed')
    with gzip.open(args.data, 'rt') as f:
        rows = json.load(f)
    train_rows = [r for r in rows if r['split'] == 'train']
    dev_rows = [r for r in rows if r['split'] == 'dev']
    original = load_prior()
    tensors = build_tensors(train_rows, args.arm, original)
    tb, hd, info = train_prior_preserving(
        tensors, original, width=args.width, seed=args.seed,
        cap_mult=args.cap_mult, epochs=args.epochs,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    head_q = export_chunn005(args.out, tb, original, hd, cap_mult=args.cap_mult)
    if args.engine:
        dev_tensors = build_tensors(dev_rows, args.arm, original)
        sfens = [c['leaf_sfen' if args.arm == 'qleaf' else 'orig_sfen'] for r in dev_rows for c in r['children']]
        py_cp = python_int_stm_scores(args.out, args.width, dev_tensors[0].numpy()).reshape(-1)
        cpp_cp = cpp_stm_scores(args.engine, args.out, sfens)
        if not np.array_equal(py_cp, cpp_cp):
            raise ValueError('Python/C++ exported score mismatch')
    info['nonzero_old'] = int(np.count_nonzero(head_q[1:16]))
    info['nonzero_new'] = int(np.count_nonzero(head_q[16:]))
    info['realized_cap_cp'] = float(np.abs(head_q[1:].astype(int)).sum() * 100.0 / fine.OUTPUT_SCALE)
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
