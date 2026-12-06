"""Describe training fit, active readouts and complete search cost after model selection."""
from itertools import combinations
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'research/experiments'))
import width_cap642 as exp
from common import save, sha


def score_children(net, rows, temperature):
    errors = []
    ranks = []
    for group in rows:
        evaluated = []
        for ids, low, high in group:
            acc = (net[np.abs(ids)-1] * np.sign(ids)[:,None]).sum(axis=0)
            acc[0] = acc[0].clip(-32768,32768)
            acc[1:] = acc[1:].clip(-256,256)
            cp = -int(np.clip(int(100*(acc @ net[-1])/32768),-24000,24000))
            errors.append(abs(1/(1+np.exp(-cp/temperature))-high))
            evaluated.append((low,high,cp))
        for (la,ha,a),(lb,hb,b) in combinations(evaluated,2):
            if abs(la-lb)>=.01 and ha!=hb:
                ranks.append((1+np.sign((a-b)*(ha-hb)))/2)
    return dict(agreement=float(np.mean(ranks)), mae=float(np.mean(errors)), pairs=len(ranks), children=len(errors))


def benchmark(names, paths):
    fixture = ROOT/'research/results/move-ranking642'
    roots = [r['sfen'] for p in sorted(fixture.glob('[0-9]*.json')) for r in json.loads(p.read_text())]
    if len(roots)!=36:
        raise ValueError('incomplete development suite')
    timings = {name:[] for name in names}
    results = {}
    order = names + list(reversed(names))
    for name in order:
        run = subprocess.run(['./ab-lab','bench','2','2','0',paths[name]], input='\n'.join(roots)+'\n',
                             text=True,capture_output=True,check=True)
        data = [line.split('\t') for line in run.stdout.splitlines()]
        if len(data)!=36 or any(len(r)!=7 for r in data):
            raise ValueError('incomplete search output')
        signatures = [r[:5]+r[6:] for r in data]
        if results.setdefault(name,signatures)!=signatures:
            raise ValueError('fixed-depth decisions changed between repetitions')
        timings[name].append(sum(int(r[5]) for r in data))
    values = {}
    for name in names:
        counts = results[name]
        nodes = sum(int(r[2]) for r in counts)
        values[name] = dict(nodes=nodes, qnodes=sum(int(r[3]) for r in counts), elapsed_us=timings[name],
                            median_suite_us=statistics.median(timings[name]),
                            nodes_per_second=round(nodes*1e6/statistics.median(timings[name])))
    return dict(roots=roots, order=order, depth=2, qdepth=2, pvs=False, history='empty at each SFEN',
                cpu=sorted(os.sched_getaffinity(0)), lab=sha('ab-lab'), models=values)


def main():
    os.chdir(ROOT)
    results = exp.task.pilot.load(exp.OUT/'summary.json')
    cfg = exp.task.pilot.load(exp.OUT/'config.json')
    archive = exp.task.OUT/'labels.json.gz'
    if sha(archive)!=cfg['labels']:
        raise ValueError('changed training archive')
    data = exp.task.read_archive(archive)
    groups = {k:[[ (np.asarray(exp.fit.features(c['sfen'])), c['labels']['64']['points'], c['labels']['256']['points'])
                    for c in r['children'] if exp.fit.ordinary(c)] for r in data if r['split']==k]
              for k in ('train','validation')}
    fits = {}
    paths = {}
    for name, m in results['models'].items():
        width = 16 if name=='incumbent' else int(name.split('-')[0][1:])
        path = exp.CHAMP if name=='incumbent' else exp.OUT/(name+'.nnue')
        if sha(path)!=m['sha256']:
            raise ValueError('changed export')
        paths[name] = path
        net = exp.read_net(path,width).astype(np.int64)
        validate = score_children(net,groups['validation'],results['temperature_cp'])
        if abs(validate['agreement']-m['agreement'])>1e-12 or abs(validate['mae']-m['mae'])>1e-12:
            raise ValueError('diagnostic disagrees with C++')
        fits[name] = dict(train=score_children(net,groups['train'],results['temperature_cp']),
                          nonzero_added_outputs=int(np.count_nonzero(net[-1,16:])))
    names = ['incumbent']
    for cell in results['cells']:
        candidates = [exp.model_id(cell['width'],cell['cap'],s) for s in exp.SEEDS]
        med = np.median(cell['by_seed'])
        names.append(min(candidates, key=lambda n:(abs(results['models'][n]['agreement']-med),
                         abs(results['models'][n]['mae']-cell['mae']),n)))
    report = dict(fit=sha(exp.OUT/'summary.json'), labels=cfg['labels'], script=sha(__file__),
                  train_metrics=fits, search=benchmark(names,paths))
    save(exp.OUT/'diagnostics.json', report)


if __name__=='__main__':
    main()
