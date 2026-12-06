"""Screen a fixed material baseline with a bounded correction from the 642 student."""
from collections import Counter
from contextlib import ExitStack, closing
import gzip
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'research'), str(ROOT/'az')]
from common import manifest, revision, save, sha
from eval_match import AlphaBetaPlayer, Player, play_game
from train import FEATURES, ROLES

STUDENT = Path('research/models/az642-signed16.nnue')
OUT = Path('research/results/material-prior642')
WORK = Path('research/runs/material-prior642')
PAIRS = 12
FIRST_SEED = 1074200


def export_candidate():
    data = STUDENT.read_bytes()
    if data[:8] != b'CHUNN001' or len(data) != 8 + (FEATURES+1)*16*2:
        raise ValueError('expected a signed 16-unit NNUE model')
    matrix = np.frombuffer(data[8:], dtype='<i2').reshape(-1, 16).copy()
    table, head = matrix[:-1], matrix[-1]
    table[:,0] = 0
    values = [int(v) for v in subprocess.check_output(['./ab-lab','material'], text=True).split()]
    for index, (role, value) in enumerate(zip(ROLES, values, strict=True)):
        if value % 2:
            raise ValueError('material table requires finer than two-cp units')
        # One linear accumulator unit represents two material/advancement cp.
        table[index,0] = value // 2
        for square in range(144):
            progress = 11 - square // 12
            bonus = 0 if role in ('k','+e') else progress
            if role in ('p','l') and progress == 11:
                bonus = -value // 2
            table[len(ROLES) + 144*index + square,0] = bonus
    head[0] = round(2 * 32768 / 100)
    head[1:] = np.rint(head[1:].astype(float) / 4).astype('<i2')
    path = OUT/'candidate.nnue'
    payload = data[:8] + matrix.tobytes()
    if path.exists() and path.read_bytes() != payload:
        raise ValueError(f'a different candidate already exists at {path}')
    if not path.exists():
        tmp = path.with_suffix('.tmp')
        tmp.write_bytes(payload)
        tmp.replace(path)
    return path, sum(abs(int(x)) for x in head[1:]) * 100 / 128


def paired_games(candidate, opponent, name):
    directory = WORK/name
    directory.mkdir(parents=True, exist_ok=True)
    games = []
    for pair in range(PAIRS):
        seed = FIRST_SEED + pair
        for color in (0, 1):
            path = directory/f'{pair:02d}-{color}.json'
            if not path.exists():
                with ExitStack() as stack:
                    ref = stack.enter_context(closing(Player('./chushogi-gen', '')))
                    div = stack.enter_context(closing(Player('./chushogi-gen', 'go random', seed=seed)))
                    players = []
                    for evaluator in (candidate, opponent):
                        player = stack.enter_context(closing(AlphaBetaPlayer('./chushogi-ab', str(evaluator), 0)))
                        player.go = 'go depth 2'
                        player.send('setoption name QDepth value 2')
                        player.send('usinewgame')
                        players.append(player)
                    moves = []
                    score, reason = play_game(*players, ref, color, seed, opening_plies=10, div=div, moves=moves)
                save(path, dict(pair=pair, opening=10, seed=seed, side_a=color,
                                score=score, reason=reason, moves=moves))
            games.append(json.loads(path.read_text()))
        if games[-2]['moves'][:10] != games[-1]['moves'][:10]:
            raise ValueError(f'unpaired openings for seed {seed}')
    pair_scores = [(g['score']+h['score'])/2 for g,h in zip(games[::2],games[1::2])]
    mean = statistics.mean(pair_scores)
    radius = math.sqrt(math.log(40)/(2*PAIRS))
    counts = Counter(g['score'] for g in games)
    summary = dict(wins=counts[1], draws=counts[.5], losses=counts[0], score=mean,
                   pairs=PAIRS, pair_scores=pair_scores, interval95=[max(0,mean-radius),min(1,mean+radius)],
                   reasons=dict(Counter(g['reason'] for g in games)))
    print(name, summary, flush=True)
    return dict(config=dict(pairs=PAIRS, opponent=str(opponent)), games=games, summary=summary)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    candidate, bound = export_candidate()
    files = [STUDENT,candidate,'chushogi-ab','chushogi-gen','ab-lab','az/eval_match.py',
             'research/train.py',str(Path(__file__).relative_to(ROOT))]
    config = dict(files={str(p):sha(p) for p in files}, revision=revision(), rules='lishogi',
                  pairs=PAIRS, seed=FIRST_SEED, opening_plies=10, depth=2, qdepth=2, threads=1,
                  advance=2, pvs=False, repeat=4, cap=1000, max_correction_cp=bound)
    manifest(OUT, config)
    manifest(WORK, config)
    subprocess.run([sys.executable, 'tests/ab_export_test.py', str(candidate)], check=True)
    subprocess.run(['./ab-tests', str(candidate)], check=True)
    results = {name: paired_games(candidate, evaluator, name) for name, evaluator in
               [('handcrafted','handcrafted'), ('student',STUDENT)]}
    for left,right in zip(results['handcrafted']['games'], results['student']['games'], strict=True):
        assert left['moves'][:10] == right['moves'][:10]
    tmp = OUT/'games.tmp'
    tmp.write_bytes(gzip.compress(json.dumps(results,separators=(',',':')).encode(),mtime=0))
    subprocess.run([sys.executable,'tests/ab_replay.py',str(tmp)], check=True)
    tmp.replace(OUT/'games.json.gz')
    save(OUT/'summary.json', {name:r['summary'] for name,r in results.items()})


if __name__ == '__main__':
    main()
