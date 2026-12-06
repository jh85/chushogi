"""Check archived WDL labels against the AZ player's reported root probabilities."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'research'))
from common import sha
from match import eval_server, INITIAL, Player


p = argparse.ArgumentParser(description=__doc__)
p.add_argument('games', type=Path)
p.add_argument('labels', type=Path)
p.add_argument('checkpoint', type=Path)
args = p.parse_args()
cfg = json.loads((args.labels / 'config.json').read_text())
assert sha(args.checkpoint) == cfg['checkpoint']
samples = {}
for path in sorted((args.labels / 'wdl').glob('*.json')):
    labels = json.loads(path.read_text())
    rows = (args.labels / f'{path.stem}.tsv').read_text().splitlines()
    for row, prior, wdl in zip(rows, labels['prior_occurrences'], labels['probabilities'], strict=True):
        ply = int(row.split('\t')[0].split()[-1]) - 1
        samples.setdefault((ply % 2, prior), (path.stem, ply, wdl))
    if len(samples) == 6:
        break
assert set(samples) == {(side, prior) for side in (0, 1) for prior in (0, 1, 2)}
errors = []
with TemporaryDirectory() as tmp, eval_server(str(args.checkpoint), Path(tmp)) as port:
    with closing(Player('./chushogi-az', '', port=port)) as az:
        for seed, ply, wdl in samples.values():
            game = json.loads((args.games / 'games' / f'{seed}.json').read_text())
            az.cmd('position sfen ' + INITIAL + ' moves ' + ' '.join(game['moves'][:ply]), 'ok')
            result = json.loads(az.cmd('analyze az --sims 1 --batch 1 --mate-nodes 0 --repetition fourfold',
                                       'analysis'))
            errors.append(max(abs(a-b) for a, b in zip(wdl, result['root_wdl'], strict=True)))
assert max(errors) < .002, errors  # Engine wire format rounds inputs/logits to FP16.
print(f'Six root WDL checks on both colors and all repetition planes, max error {max(errors):.6g}')
