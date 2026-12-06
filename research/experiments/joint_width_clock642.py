"""Run a fixed opening-matched clock ladder on the frozen joint-width 642 exports."""
import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import random
import subprocess
import sys

import joint_width_match642 as baseline
from common import manifest, sha

ROOT, SNAP, SOURCE = baseline.ROOT, baseline.SNAP, baseline.OUT
NAME = 'joint-width-clock642'
OUT, RUN = ROOT/'research/results'/NAME, ROOT/'research/runs'/NAME
CLOCKS = (1000, 2000, 4000, 8000)
SELECTION_SEED, BOOTSTRAP = 1724200, 1734200
PER_CELL = 12
PAIRS = PER_CELL * 2 * len(baseline.SEEDS)


def sample(rows):
    rng = random.Random(SELECTION_SEED)
    strata = {}
    for seed in baseline.SEEDS:
        for color in (0, 1):
            cell = sorted((r for r in rows if (r['fit_seed'], r['first_narrow_side']) == (seed, color)),
                          key=lambda r: r['pair'])
            if len(cell) != 40:
                raise ValueError('Unexpected historical seed/color stratum size')
            rng.shuffle(cell)
            strata[seed, color] = cell[:PER_CELL]
    ordered = []
    for j in range(PER_CELL):
        for color in (0, 1):
            for seed in baseline.SEEDS:
                row = strata[seed, color][j]
                ordered.append(dict(row, source_pair=row['pair'], pair=len(ordered)))
    return ordered


def prepare():
    original = baseline.read(SOURCE/'config.json')
    summary = baseline.read(SOURCE/'summary.json')
    if (original['ms'] != 250 or original['driver'] != sha(baseline.__file__)
            or summary['protocol'] != sha(SOURCE/'config.json')
            or summary['archive'] != sha(SOURCE/'games.json.gz')):
        raise ValueError('Historical 250 ms control differs from the verified match')
    for name, expected in original['files'].items():
        if sha(SNAP/name) != expected:
            raise ValueError(f'Frozen runtime mismatch: {name}')
    rows = sample(original['openings'])
    common = dict(original, openings=rows, pairs=len(rows), source_protocol=summary['protocol'],
                  source_archive=summary['archive'], scheduler=original['driver'], driver=sha(__file__),
                  design=sha(Path(__file__).with_name(NAME+'.md')), selection_seed=SELECTION_SEED,
                  bootstrap=BOOTSTRAP, resamples=50000, clocks=list(CLOCKS), historical_ms=250)
    configs = {}
    for ms in CLOCKS:
        config = dict(common, ms=ms)
        manifest(OUT/str(ms), config)
        configs[ms] = config
    return configs


@contextmanager
def clock_paths(ms):
    # The original scheduler reads its progress and config paths from these globals.
    previous = baseline.RUN, baseline.OUT
    baseline.RUN, baseline.OUT = RUN/str(ms), OUT/str(ms)
    try:
        yield
    finally:
        baseline.RUN, baseline.OUT = previous


def status():
    for ms in CLOCKS:
        pairs = RUN/str(ms)/'pairs'
        verified = (OUT/str(ms)/'summary.json').is_file()
        print(f'{ms:4d} ms  {len(list(pairs.glob("*/game-*.json")))}/{2*PAIRS} games, '
              f'{len(list(pairs.glob("*/summary.json")))}/{PAIRS} pairs, verified={verified}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--status', action='store_true')
    if parser.parse_args().status:
        status()
        return
    os.chdir(ROOT)
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for ms, config in prepare().items():
            print(f'Starting {ms} ms, {PAIRS} opening pairs', flush=True)
            with clock_paths(ms):
                baseline.play(config)
            subprocess.run([sys.executable, str(Path(__file__).with_name('joint_width_clock_report642.py')),
                            str(ms)], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
