"""Adapt the registered same-width model names to the frozen paired-game worker."""
from contextlib import closing
import json
import os
from pathlib import Path
import sys

import budget_game642 as worker
from common import manifest, save, sha


def for_worker(cfg):
    # The older worker keys its binaries and exports by the arm's width. Here
    # the two arms have identical widths, so use their model IDs for lookups.
    return dict(cfg, **{arm:dict(cfg[arm],width=cfg[arm]['model']) for arm in ('challenger','control')})


def receipt(cfg,row,protocol,core):
    result=worker.receipt(for_worker(cfg),row,protocol,core)
    result['files']['research/budget_game642.py']=cfg['files']['research/budget_game642.py']
    return dict(result,challenger=cfg['challenger'],control=cfg['control'])


def main(config_path, directory, pair, core):
    cfg=json.loads(Path(config_path).read_bytes())
    core=int(core)
    row=cfg['openings'][int(pair)]
    if row['pair']!=int(pair) or core not in cfg['cores']:
        raise ValueError('Unregistered dispatch')
    os.sched_setaffinity(0,[core])
    directory=Path(directory)
    block=receipt(cfg,row,sha(config_path),core)
    if any(sha(n)!=digest for n,digest in block['files'].items()):
        raise ValueError('Changed worker inputs')
    manifest(directory,block)
    runtime=for_worker(cfg)
    with closing(worker.Player('./chushogi-gen','')) as ref:
        ref.cmd('rules '+cfg['rules'],'ok')
        for side in (row['first_challenger_side'],1-row['first_challenger_side']):
            path=directory/f'game-{side}.json'
            if not path.exists():
                save(path,worker.play(runtime,row,side,ref))
    save(directory/'summary.json',dict(pair=row['pair'],games=[sha(directory/f'game-{s}.json') for s in (0,1)]))


if __name__=='__main__':
    main(*sys.argv[1:])
