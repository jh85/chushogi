"""Find legal mirrored opening replies that leave the signed NNUE input unchanged."""
from collections import Counter
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'research'), str(ROOT/'az')]
from eval_match import INITIAL, Player
from train import features


def effective_features(sfen, encoding='signed'):
    counts = Counter()
    for row in features(sfen, encoding):
        counts[abs(row)] += 1 if row > 0 else -1
    return {row: count for row, count in counts.items() if count}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--compare', action='store_true', help='measure both encodings on the same boards')
    args = p.parse_args()
    ref = Player('./chushogi-gen', '')
    initial = effective_features(INITIAL)
    positions = {INITIAL.split()[0]: ('startpos', INITIAL)}
    mirror = str.maketrans('abcdefghijkl', 'lkjihgfedcba')
    try:
        ref.cmd('position sfen ' + INITIAL, 'ok')
        moves = ref.cmd('legal', 'legal').split()
        for move in moves:
            reply = move.translate(mirror)
            ref.cmd(f'position sfen {INITIAL} moves {move}', 'ok')
            if reply not in ref.cmd('legal', 'legal').split():
                continue
            ref.cmd('move ' + reply, 'ok')
            sfen = ref.cmd('sfen', 'sfen')
            if effective_features(sfen) == initial:
                positions.setdefault(sfen.split()[0], (f'{move} {reply}', sfen))
    finally:
        ref.close()
    if args.compare:
        for encoding, name in [('signed','pilot'), ('color','color16')]:
            keys = set()
            commands = [f'setoption name EvalFile value research/models/{name}.nnue']
            for _, sfen in positions.values():
                keys.add(frozenset(effective_features(sfen, encoding).items()))
                commands.extend(['position sfen ' + sfen, 'eval'])
            run = subprocess.run(['./chushogi-ab'], input='\n'.join(commands + ['quit', '']),
                                 text=True, capture_output=True, check=True)
            scores = [int(s.split()[1]) for s in run.stdout.splitlines() if s.startswith('eval ')]
            assert len(scores) == len(positions)
            print(encoding, len(positions), 'boards,', len(keys), 'distinct inputs,',
                  len(set(scores)), 'distinct static scores')
        return
    roots = ''.join(sfen + '\n' for _, sfen in positions.values())
    result = subprocess.run(['./ab-lab', 'bench', '2', '2', '0'], input=roots,
                            text=True, capture_output=True, check=True)
    scores = [int(line.split()[1]) for line in result.stdout.splitlines()]
    print(json.dumps(dict(zip((moves for moves, _ in positions.values()), scores, strict=True)),
                     indent=2))


if __name__ == '__main__':
    main()
