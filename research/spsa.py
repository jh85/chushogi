"""Resumable SPSA for the handcrafted advancement bonus."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
from common import source_digest, manifest, save, sha

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('out', type=Path)
p.add_argument('--iterations', type=int, default=3)
p.add_argument('--pairs', type=int, default=1)
p.add_argument('--seed', type=int, default=60000)
p.add_argument('--ms', type=int, default=8)
p.add_argument('--cpu', type=int, default=0)
a = p.parse_args()
if min(a.iterations, a.pairs, a.ms) < 1:
    p.error('positive iteration, pair and time budgets required')
manifest(a.out, dict(seed=a.seed, pairs=a.pairs, ms=a.ms, cpu=a.cpu, parameter='Advance', source_digest=source_digest(),
                     initial=2, low=0, high=12, c=2, gain=4, engine=sha('chushogi-ab'),
                     harness=sha('research/match.py'), tuner=sha(__file__)))
x = 2.
for k in range(a.iterations):
    path = a.out / f'iteration-{k}.json'
    if path.exists():
        x = json.loads(path.read_text())['next']
        continue
    rng = random.Random(a.seed + k)
    sign = rng.choice((-1, 1))
    c = max(1, round(2/(k+1)**.101))
    plus, minus = [max(0, min(12, round(x + d*c))) for d in (sign,-sign)]
    run = a.out / f'match-{k}'
    subprocess.run([sys.executable, 'research/match.py', str(run), '--all-openings', '--pairs', str(a.pairs),
                    '--ms', str(a.ms), '--seed', str(a.seed + k*a.pairs), '--cpu', str(a.cpu),
                    '--opt-a', f'Advance={plus}', '--opt-b', f'Advance={minus}'], check=True)
    score = json.loads((run/'summary.json').read_text())['score']
    # Difference of head-to-head utilities (+1 win / -1 loss), divided by
    # the actual signed perturbation span after integer rounding at bounds.
    gradient = (2*score-1)/(plus-minus)
    nxt = max(0., min(12., x + 4/(k+1)**.602 * gradient))
    save(path, dict(start=x, plus=plus, minus=minus, score=score, gradient=gradient, next=nxt))
    x = nxt
print(f'Advance candidate = {round(x)}')
