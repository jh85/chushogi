"""Run the preregistered CPU width and learning-rate comparison for iteration 642."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

import numpy as np

from distill642_games import CHECKPOINT, ROOT
from distill_eval import evaluate
from color16_bench import measure
from common import manifest, save, sha

PY = sys.executable
SEEDS = (37, 38, 39)
RATES = (.0003, .001)
WIDTHS = (16, 64)
OUT = Path('research/results/distill642')


def load(path):
    return json.loads(path.read_text())


def run(cmd, log):
    log.parent.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    with log.open('a') as f:
        subprocess.run(list(map(str,cmd)), stdout=f, stderr=subprocess.STDOUT, check=True)
        print(f'Elapsed this invocation {time.monotonic()-start:.2f} seconds', file=f)


def label(checkpoint, source, dest, cpus, workers):
    run(['taskset','-c',cpus,PY,'research/distill.py',ROOT/source,checkpoint,ROOT/dest,
         '--workers',workers,'--threads',2], ROOT/(dest+'.log'))


def validation():
    ds = ROOT/'labels'
    cfg = load(ds/'config.json')
    sfens, targets = [], []
    for seed in cfg['source_config']['validation_seeds']:
        rows = (ds/f'{seed}.tsv').read_text().splitlines()
        probs = load(ds/'wdl'/f'{seed}.json')['probabilities']
        for row, (win,draw,_) in zip(rows,probs,strict=True):
            sfens.append(row.split('\t')[0])
            targets.append(win+.5*draw)
    if len(targets)!=4500:
        raise RuntimeError('validation count differs from experiment design')
    return sfens, np.array(targets)


def train():
    sfens, targets = validation()
    def fit(job):
        cpu,(width,rate,seed) = job
        d = ROOT/'fits'/f'w{width}-lr{rate}-s{seed}'
        run(['taskset','-c',cpu,PY,'research/train.py',ROOT/'labels',d,'--width',width,'--lr',rate,
             '--seed',seed,'--split-seed',37,'--epochs',12], d/'run.log')
        metrics = load(d/'metrics.json')
        if (metrics['train']['samples'],metrics['validation']['samples'])!=(50000,4500):
            raise RuntimeError(f'wrong training split in {d}')
        net = d/'best.nnue'
        errors = np.abs(.5+evaluate(net,sfens)/1200-targets)
        return dict(width=width,lr=rate,seed=seed,network=sha(net),path=str(net),
                    exact_validation_mae=float(errors.mean()),metrics=metrics)
    jobs = list(itertools.product(WIDTHS,RATES,SEEDS))
    with ThreadPoolExecutor(len(jobs)) as pool:
        rows = list(pool.map(fit, enumerate(jobs)))
    chosen = []
    for width in WIDTHS:
        groups = [[r for r in rows if r['width']==width and r['lr']==lr] for lr in RATES]
        group = min(groups,key=lambda g:(statistics.mean(r['exact_validation_mae'] for r in g),g[0]['lr']))
        chosen.append(sorted(group,key=lambda r:(r['exact_validation_mae'],r['seed']))[1])
    save(OUT/'selection.json',dict(trials=rows, frozen=chosen))
    return chosen


def match(models, ms, grace):
    parent = ROOT/'match'/str(ms)
    def block(cpu):
        d = parent/f'block{cpu}'
        run([PY,'research/match.py',d,'--a',models[1],'--b',models[0],'--cpu',cpu,
             '--pairs',1,'--all-openings','--seed',894200+cpu,'--ms',ms,'--grace',grace,'--qdepth',2],
            d/'worker.log')
        return dict(config=load(d/'config.json'),summary=load(d/'summary.json'),
                    games=[load(d/f'game-0000-{side}.json') for side in (0,1)])
    with ThreadPoolExecutor(16) as pool:
        blocks = list(pool.map(block,range(16)))
    archive = OUT/f'match-{ms}.json.gz'
    archive.write_bytes(gzip.compress(json.dumps(dict(enumerate(blocks)),separators=(',',':')).encode(),mtime=0))
    run([PY,'tests/ab_replay.py',archive],parent/'replay.log')
    games=[g for b in blocks for g in b['games']]
    counts=Counter(g['score'] for g in games)
    score=statistics.mean(g['score'] for g in games)
    radius=math.sqrt(math.log(40)/(2*len(blocks)))
    return dict(ms=ms,pairs=len(blocks),wins64=counts[1],draws=counts[.5],losses64=counts[0],score64=score,
                interval95=[max(0,score-radius),min(1,score+radius)],
                reasons=dict(Counter(g['reason'] for g in games)),archive=sha(archive))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    args=p.parse_args()
    if sha(args.checkpoint)!=CHECKPOINT:
        p.error('expected the frozen iteration 642 checkpoint')
    ROOT.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    OUT.mkdir(parents=True,exist_ok=True)
    manifest(OUT,dict(teacher=CHECKPOINT, step=128600, widths=list(WIDTHS), rates=list(RATES),
                      seeds=list(SEEDS), epochs=12, positions=[50000,4500,4500],
                      files={s:sha(s) for s in [__file__,'research/experiments/distill642_games.py',
                      'research/distill.py','research/train.py','research/match.py',
                      'research/experiments/distill_eval.py','chushogi-ab','chushogi-az','ab-lab','chushogi-gen']}))
    if not (ROOT/'counts.json').exists():
        run([PY,'research/experiments/distill642_games.py',args.checkpoint],ROOT/'generation.log')
    print('Game generation complete. Labelling with iteration 642.',flush=True)
    with ThreadPoolExecutor(2) as pool:
        jobs=[pool.submit(label,args.checkpoint,*args_) for args_ in
              [('train-games','labels','0-11',6),('test-games','test-labels','12-15',2)]]
        for job in jobs:
            job.result()
    run(['taskset','-c',0,PY,'tests/ab_teacher_test.py',ROOT/'train-games',ROOT/'labels',args.checkpoint],
        ROOT/'teacher-check.log')
    print('Teacher labels verified. Fitting the 12 model configurations.',flush=True)
    chosen=train()
    models=[]
    for row in chosen:
        path=Path(f'research/models/az642-signed{row["width"]}.nnue')
        tmp=path.with_suffix('.tmp')
        shutil.copyfile(row['path'],tmp)
        tmp.replace(path)
        run([PY,'tests/ab_export_test.py',path],ROOT/f'export{row["width"]}.log')
        run(['./ab-tests',path],ROOT/f'engine{row["width"]}.log')
        models.append(str(path))
    print('Selected exports frozen. Evaluating fresh games and search speed.',flush=True)
    run([PY,'research/experiments/distill_eval.py',ROOT/'labels',ROOT/'test-labels',OUT/'audit.json',*models],
        ROOT/'audit.log')
    original=os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0,[4])
        fixtures=Path('tests/perft_cases.tsv').read_text().splitlines(keepends=True)
        benches={m:[] for m in models}
        for i in range(4):
            for m in models[::1 if i%2==0 else -1]:
                benches[m].append(measure(m,fixtures))
        save(OUT/'bench.json',benches)
    finally:
        os.sched_setaffinity(0,original)
    for ms,grace in ((24,10),(250,40)):
        print(f'Playing 16 fresh pairs at {ms} ms/move.',flush=True)
        result=match(models,ms,grace)
        save(OUT/f'summary-{ms}.json',result)
        print(result,flush=True)


if __name__=='__main__':
    main()
