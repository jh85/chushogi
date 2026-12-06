"""Blind, full-history three-ply proof diagnostic on every frozen held-out defense."""
from collections import Counter
from pathlib import Path
import os
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
import surviving_defenses642 as exp
from common import manifest, save, sha

DEPTH,NODES=3,150000


def run():
    os.chdir(exp.ROOT)
    binary=exp.RUN/'defense-proof'
    sources=['research/diagnostics/defense_proof.cpp','src/ab/state.cpp','src/ab/solve.cpp',
             *[f'src/{s}.cpp' for s in ('types','position','sfen','usi','movegen','status')]]
    subprocess.run(['g++','-O2','-std=c++17','-Wall','-Wextra','-Isrc',*sources,'-o',binary],check=True)
    directory=exp.OUT/'proof'
    plan=exp.task.read_archive(exp.OUT/'plan.json.gz')
    held=[r for r in plan if r['split']=='test']
    manifest(directory,dict(driver=sha(__file__),binary=sha(binary),sources={p:sha(p) for p in sources},
             plan=sha(exp.OUT/'plan.json.gz'),depth=DEPTH,budget=NODES,
             cpu=sorted(os.sched_getaffinity(0)),selection='all frozen held-out candidates; teacher and learner scores unread'))
    inputs=[c['sfen']+'\t'+' '.join([*r['moves'],c['move']]) for r in held for c in r['children']]
    start=time.monotonic()
    result=subprocess.run([binary,str(DEPTH),str(NODES)],input='\n'.join(inputs)+'\n',text=True,capture_output=True)
    if result.returncode: raise ValueError(result.stderr)
    lines=result.stdout.splitlines()
    if len(lines)!=len(inputs): raise ValueError('missing proof outcomes')
    records=[]
    for i,r in enumerate(held):
        cs=[]
        for c,line in zip(r['children'],lines[2*i:2*i+2],strict=True):
            verdict,nodes,win=line.split('\t')
            if verdict not in ['win','unknown','no-within-depth']: raise ValueError('unexpected proof verdict')
            cs.append(dict(defense=c['move'],verdict=verdict,nodes=int(nodes),winning_attack=win if verdict=='win' else None))
        records.append(dict(seed=r['seed'],source=r['source'],children=cs))
    exp.pilot.archive(directory/'positions.json.gz',records)
    summary={}
    for source in ('natural','guided'):
        group=[r for r in records if r['source']==source]
        summary[source]=dict(children=dict(Counter(c['verdict'] for r in group for c in r['children'])),
            pairs=dict(Counter('/'.join(sorted(c['verdict'] for c in r['children'])) for r in group)))
    save(directory/'summary.json',dict(by_source=summary,elapsed_seconds=time.monotonic()-start,
            nodes=sum(c['nodes'] for r in records for c in r['children']),archive=sha(directory/'positions.json.gz')))
    print(summary,flush=True)


if __name__=='__main__':
    run()
