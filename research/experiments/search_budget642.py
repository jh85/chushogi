"""Run the frozen 16-channel time-odds ladder and two search-work comparisons."""
import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys

import joint_width_clock642 as previous
from common import manifest, revision, sha

base, ROOT, read = previous.baseline, previous.ROOT, previous.baseline.read
NAME = 'search-budget642'
OUT, RUN = ROOT/'research/results'/NAME, ROOT/'research/runs'/NAME
SNAP = RUN/'snapshot'
CLOCKS = (250, 1000, 2000, 4000, 8000)
CONDITIONS = ('self-250','equal-nodes','time-handicap', *(f'self-{ms}' for ms in CLOCKS[1:]))
WORKER = 'research/paired_native_game.py'


def prepare():
    src = previous.OUT/'1000/config.json'
    cfg = read(src)
    histfile = previous.OUT/'historical.json'
    hist = read(histfile)
    if (hist['subset_protocol'] != sha(src) or hist['protocol'] != sha(previous.SOURCE/'config.json')
            or hist['source_archive'] != sha(previous.SOURCE/'games.json.gz')
            or cfg['scheduler'] != sha(base.__file__)
            or cfg['openings'] != previous.sample(read(previous.SOURCE/'config.json')['openings'])):
        raise ValueError('Historical schedule, frozen sources or scheduler changed')
    files = {}
    for n, old_hash in cfg['files'].items():
        srcfile = previous.SNAP/n
        if sha(srcfile) != old_hash:
            raise ValueError(f'Historical snapshot changed: {n}')
        if n == WORKER:
            srcfile = Path(__file__).with_name('budget_game642.py')
        dst = SNAP/n
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            if n == WORKER:
                shutil.copyfile(srcfile, dst)
                dst.chmod(0o444)
            else:
                dst.symlink_to(srcfile)
        files[n] = sha(srcfile)
        if sha(dst) != files[n]:
            raise ValueError(f'New study snapshot changed: {n}')
    rows = [dict(r, first_challenger_side=1-r['first_narrow_side']) for r in cfg['openings']]
    rate = hist['play']['16']['nodes_per_second'] / hist['play']['1024']['nodes_per_second']
    nodes = 10000 * round(hist['play']['16']['median_nodes']/10000)
    handicap = 10 * round(250 * rate / 10)
    if (nodes, handicap) != (170000, 700):
        raise ValueError('Control-derived budgets differ from registered design')
    fixed = {k:cfg[k] for k in ('engines','networks','fit','training_seeds','pairs','cpu','cores','gpu',
                                 'threads','memory','rules','cap','occurrences','options','grace_ms')}
    common = dict(fixed, openings=rows, files=files, watchdog_s=120, driver=sha(__file__),
                  scheduler=cfg['scheduler'], design=sha(Path(__file__).with_name(NAME+'.md')),
                  source_schedule=sha(src), baseline_archive=hist['source_archive'], calibration=sha(histfile),
                  measured_nps_ratio=rate, bootstrap=1744200, resamples=50000, revision=revision())
    configs = {}
    for label in CONDITIONS:
        if label == 'equal-nodes':
            arm, other = dict(width=1024, kind='nodes', value=nodes), dict(width=16, kind='nodes', value=nodes)
        else:
            width, ms = (1024, handicap) if label == 'time-handicap' else (16, int(label.split('-')[1]))
            arm, other = dict(width=width, kind='movetime', value=ms), dict(width=16, kind='movetime', value=250)
        configs[label] = dict(common, label=label, challenger=arm, control=other)
        manifest(OUT/label, configs[label])
    return configs


@contextmanager
def paths(label):
    old = base.RUN, base.OUT, base.SNAP
    base.RUN, base.OUT, base.SNAP = RUN/label, OUT/label, SNAP
    try:
        yield
    finally:
        base.RUN, base.OUT, base.SNAP = old


def status():
    for label in CONDITIONS:
        root = RUN/label/'pairs'
        print(f'{label:<14} {len(list(root.glob("*/game-*.json"))):3}/{2*previous.PAIRS} games, '
              f'{len(list(root.glob("*/summary.json"))):2}/{previous.PAIRS} pairs, '
              f'verified={(OUT/label/"summary.json").exists()}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    if args.status:
        status()
        return
    os.chdir(ROOT)
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        configs = prepare()
        if args.prepare:
            return
        for label, cfg in configs.items():
            print('Starting', label, cfg['challenger'], 'vs', cfg['control'], flush=True)
            with paths(label):
                base.play(cfg)
            subprocess.run([sys.executable, str(Path(__file__).with_name('search_budget_report642.py')),
                            label], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
