"""Paired 250 ms strength match for the 32x32 readout and 8-unit controls."""
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

import stacked_nnue742 as exp
from common import manifest, save, sha

ROOT = exp.data.ROOT
OUT = exp.OUT / 'match-250-v3'
PAIRS_PER_SEED = 24
OPENING_SEEDS = (1942000, 1942024, 1942048)
CPU = 15


def main():
    generator = ROOT/'research/runs/scale742/match-snapshot/chushogi-gen'
    gen_dest = exp.BUILD/'chushogi-gen'
    if not gen_dest.exists():
        shutil.copy2(generator, gen_dest)
    # match.py intentionally hashes the working-directory sources and gets its
    # git revision from cwd. Give it an isolated, source-identical run directory
    # with the experimental binary rather than replacing the repository engine.
    work = exp.BUILD/'match-cwd'
    work.mkdir(parents=True,exist_ok=True)
    shutil.copy2(ROOT/'Makefile',work/'Makefile')
    shutil.copytree(ROOT/'src',work/'src',dirs_exist_ok=True)
    (work/'research').mkdir(exist_ok=True)
    for path in list((ROOT/'research').glob('*.py'))+list((ROOT/'research').glob('*.cpp')):
        shutil.copy2(path,work/'research'/path.name)
    git_marker = ROOT/'.git'
    gitdir = (git_marker.read_text().strip().split(': ',1)[1]
              if git_marker.is_file() else str(git_marker))
    (work/'.git').write_text('gitdir: '+str((ROOT/gitdir).resolve() if not Path(gitdir).is_absolute() else gitdir)+'\n')
    shutil.copy2(exp.BUILD/'chushogi-ab',work/'chushogi-ab')
    if not (work/'chushogi-gen').exists():
        shutil.copy2(gen_dest,work/'chushogi-gen')
    nets = {str(seed): {
        'wide': exp.RUN/f'32x32-u3648/{seed}/candidate.nnue',
        'control': exp.data.RUN/f'fit/full/{seed}/step-3648.nnue'} for seed in exp.SEEDS}
    cfg = dict(driver=sha(__file__), evaluator_match='stacked 32x32 versus single-layer 8-unit',
        teacher_labels=exp.data.TEACHER, training_updates=3648, seeds=list(exp.SEEDS),
        pairs_per_seed=PAIRS_PER_SEED, opening_seeds=list(OPENING_SEEDS), opening_plies=10,
        movetime_ms=250, grace_ms=40, qdepth=2, threads=1, cpu=CPU,
        rules='lishogi', repetition=4, ply_cap=1000, engine=sha(exp.BUILD/'chushogi-ab'),
        generator=sha(gen_dest), networks={s:{k:sha(p) for k,p in v.items()} for s,v in nets.items()})
    manifest(OUT,cfg)
    for seed,opening_seed in zip(exp.SEEDS,OPENING_SEEDS,strict=True):
        run = OUT/str(seed)
        if (run/'summary.json').exists():
            continue
        command = [sys.executable,str(ROOT/'research/match.py'),str(run),'--a',str(nets[str(seed)]['wide']),
            '--b',str(nets[str(seed)]['control']),'--pairs',str(PAIRS_PER_SEED),
            '--ms','250','--grace','40','--qdepth','2','--seed',str(opening_seed),
            '--opening','10','--cpu',str(CPU)]
        with (OUT/f'{seed}.log').open('a') as log:
            subprocess.run(command,cwd=work,stdout=log,stderr=subprocess.STDOUT,check=True)
    pair_rows=[]
    totals=Counter()
    for seed in exp.SEEDS:
        records=[json.loads(p.read_text()) for p in sorted((OUT/str(seed)).glob('game-*.json'))]
        if len(records)!=2*PAIRS_PER_SEED:
            raise ValueError(f'incomplete match for seed {seed}: {len(records)} games')
        grouped={}
        for r in records:
            grouped.setdefault(r['pair'],[]).append(r['score'])
            totals['wins' if r['score']==1 else 'losses' if r['score']==0 else 'draws']+=1
        if any(len(v)!=2 for v in grouped.values()):
            raise ValueError('an opening lacks its color-reversed game')
        for pair,scores in sorted(grouped.items()):
            pair_rows.append(dict(training_seed=seed,pair=pair,score=float(np.mean(scores))))
    point=float(np.mean([r['score'] for r in pair_rows]))
    rng=np.random.default_rng(1942842)
    boot=np.empty(50000)
    groups={s:np.array([r['score'] for r in pair_rows if r['training_seed']==s]) for s in exp.SEEDS}
    for i in range(len(boot)):
        boot[i]=np.mean([np.mean(g[rng.integers(0,len(g),len(g))]) for g in groups.values()])
    report=dict(protocol=sha(OUT/'config.json'),games=2*len(pair_rows),pairs=len(pair_rows),
        wins=totals['wins'],draws=totals['draws'],losses=totals['losses'],score=point,
        paired_bootstrap95=np.quantile(boot,[.025,.975]).tolist(),pairs_by_seed={str(s):PAIRS_PER_SEED for s in exp.SEEDS},
        pair_scores=pair_rows,referee_replay='the match driver uses the lishogi referee for every ply')
    save(OUT/'summary.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='pair_scores'},indent=2))


if __name__=='__main__':
    main()
