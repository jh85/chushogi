"""Label sampled engine games with a frozen AlphaZero checkpoint's side-to-move value."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys

import numpy as np
import torch

from common import manifest, save, sha
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'az'))
from encode import Position, encode_position
from eval_match import INITIAL, Player
from model import ChuNet

CP_SCALE = 600


def source_game(directory, seed):
    game = json.loads((directory / 'games' / f'{seed}.json').read_text())
    path = directory / f'{seed}.tsv'
    if game['seed'] != seed or sha(path) != game['data_sha256']:
        raise ValueError(f'inconsistent source game {seed}')
    return game, path


def replay_samples(ref, moves, rows):
    # Keep the repetition and progress planes used by the deployed AZ encoder.
    seen = Counter()
    ref.cmd('position sfen ' + INITIAL, 'ok')
    idx = 0
    for ply, move in enumerate(moves):
        sfen = ref.cmd('sfen', 'sfen')
        key = ' '.join(sfen.split()[:3])
        if idx < len(rows) and sfen == rows[idx][0]:
            if ref.cmd('status', 'status') != 'playing' or seen[key] >= 3 or ply >= 1000:
                raise ValueError(f'terminal teacher input at ply {ply}')
            yield encode_position(Position(sfen), rep_count=seen[key], ply=ply), seen[key]
            idx += 1
        seen[key] += 1
        ref.cmd('move ' + move, 'ok')
    if idx != len(rows):
        raise ValueError('sample SFEN or move number does not match the game replay')


@torch.inference_mode()
def label_game(ref, net, args, seed):
    path = args.out / f'{seed}.tsv'
    archive = args.out / 'wdl' / f'{seed}.json'
    if path.exists() and archive.exists():
        return
    game, source = source_game(args.games, seed)
    rows = [line.split('\t') for line in source.read_text().splitlines()]
    prob, previous, batch = [], [], []
    for planes, count in replay_samples(ref, game['moves'], rows):
        batch.append(planes)
        previous.append(count)
        if len(batch) == args.batch or len(previous) == len(rows):
            _, logits = net(torch.from_numpy(np.stack(batch)).to(args.device))
            p = torch.softmax(logits, dim=1).cpu().numpy()
            if not np.isfinite(p).all():
                raise ValueError(f'nonfinite teacher probabilities in game {seed}')
            prob.extend(p.tolist())
            batch.clear()
    # The middle column is the original static score for provenance only.
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as f:
        for (sfen, static, _), (win, _, loss) in zip(rows, prob, strict=True):
            print(sfen, static, round(CP_SCALE * (win - loss)), sep='\t', file=f)
    save(archive, dict(probabilities=prob, prior_occurrences=previous))
    tmp.replace(path)


def label_shard(args, seeds, cpus):
    if cpus:
        os.sched_setaffinity(0, cpus)
    torch.set_num_threads(args.threads)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    net = ChuNet()
    net.load_state_dict(state.get('model', state), strict=True)
    net.to(args.device).eval()
    with closing(Player('./chushogi-gen', '')) as ref:
        ref.cmd('rules lishogi', 'ok')
        for seed in seeds:
            label_game(ref, net, args, seed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('games', type=Path, help='searched_trajectories.py output with full move logs')
    p.add_argument('checkpoint', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--workers', type=int, default=1, help='independent CPU label workers')
    args = p.parse_args()
    if min(args.threads, args.batch, args.workers) < 1:
        p.error('batch size and worker/thread counts must be positive')
    cpus = sorted(os.sched_getaffinity(0)) if args.workers > 1 else []
    if args.workers > 1 and (args.device != 'cpu' or args.workers * args.threads > len(cpus)):
        p.error('parallel labelling requires CPU and enough assigned CPUs for each worker')
    cfg = json.loads((args.games / 'config.json').read_text())
    if (cfg['rules'], cfg['cap'], cfg['repeat']) != ('lishogi', 1000, 4):
        raise ValueError('unexpected source game rules')
    seeds = range(cfg['seed'], cfg['seed'] + cfg['games'])
    digest = hashlib.sha256()
    for seed in seeds:
        game, _ = source_game(args.games, seed)
        digest.update(json.dumps([seed, game['moves'], game['data_sha256']]).encode())
    torch.set_num_threads(args.threads)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    manifest(args.out, dict(rules=cfg['rules'], cap=cfg['cap'], repeat=cfg['repeat'],
                            seed=cfg['seed'], games=cfg['games'], source_config=cfg,
                            source_games_sha256=digest.hexdigest(), checkpoint=sha(args.checkpoint),
                            step=state.get('step'), target_kind='az_wdl_value', cp_scale=CP_SCALE,
                            target='round(cp_scale * (P(win) - P(loss))), side to move, raw value head',
                            history='full replay, prior occurrences and ply', dtype='float32',
                            torch=str(torch.__version__), numpy=np.__version__, device=args.device,
                            device_name=torch.cuda.get_device_name() if args.device=='cuda' else 'cpu',
                            batch=args.batch, threads=args.threads, workers=args.workers, labeler=sha(__file__),
                            encoder=sha('az/encode.py'), teacher_model=sha('az/model.py'),
                            referee=sha('chushogi-gen')))
    (args.out / 'wdl').mkdir(exist_ok=True)
    if args.workers == 1:
        label_shard(args, seeds, [])
    else:
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            jobs = [pool.submit(label_shard, args, seeds[i::args.workers],
                                cpus[i*args.threads:(i+1)*args.threads]) for i in range(args.workers)]
            for job in jobs:
                job.result()
    print(f'{len(seeds)} teacher-labelled games in {args.out}')


if __name__ == '__main__':
    main()
