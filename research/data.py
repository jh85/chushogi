"""Generate one independently replayable search-labelled trajectory per seed."""
import argparse
import concurrent.futures
import os
import subprocess
from pathlib import Path
from common import source_digest, manifest, revision, sha

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('out', type=Path)
p.add_argument('--games', type=int, default=96)
p.add_argument('--seed', type=int, default=2100)
p.add_argument('--workers', type=int, default=4)
a = p.parse_args()
if a.games < 2 or not 0 <= a.seed < 2**32 - a.games:
    p.error('need at least two trajectories and uint32 seeds')
manifest(a.out, dict(rules='lishogi', repeat=4, cap=1000, seed=a.seed, games=a.games,
                     engine=sha('ab-lab'), source=revision(), source_digest=source_digest(), target='STM cp depth=1 qdepth=1',
                     advance=2, generator='uniform, every seventh ply plays searched move'))


def generate(seed):
    path = a.out / f'{seed}.tsv'
    if path.exists():
        return
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as out:
        subprocess.run(['./ab-lab', 'game', str(seed)], stdout=out, check=True)
    os.replace(tmp, path)


with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
    list(pool.map(generate, range(a.seed, a.seed + a.games)))
