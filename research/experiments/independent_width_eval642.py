"""Grade independently fitted widths through the native engines on frozen development positions."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
from itertools import combinations
import json
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys

import numpy as np
import independent_width642 as train
from common import manifest, save, sha
from move_ranking import ab_player, search, static

ROOT, OUT, RUN = train.ROOT, train.OUT, train.RUN
GRADE = OUT/'grading'
WIDTHS,SEEDS = train.WIDTHS,train.SEEDS
BOOT = 1644200
FLAGS = '-O2 -std=c++17 -Wall -Wextra'
BINARIES = ('chushogi-ab','ab-tests','ab-lab')
exp = train.control.exp


def load(path):
    return json.loads(path.read_text())


def build_dir(w):
    return ROOT if w==16 else RUN/f'build-{w}'


def build(w):
    folder = build_dir(w)
    flags = FLAGS
    if w!=16:
        (folder/'research').mkdir(exist_ok=True,parents=True)
        for item in ('Makefile','src','tests','research/lab.cpp'):
            link = folder/item
            if not link.exists():
                link.symlink_to(ROOT/item)
        flags += f' -DCHU_NNUE_WIDE_WIDTH={w}'
    subprocess.run(['make','-s','-j2','CXX=g++','CXXFLAGS='+flags,*BINARIES],cwd=folder,check=True)


def freeze():
    cfg = load(OUT/'config.json')
    helpers = ['research/match.py','research/diagnostics/move_ranking.py','research/experiments/searched_trajectories.py',
               'tests/ab_export_test.py','tests/perft_cases.tsv','tests/ab_test.cpp','research/lab.cpp','Makefile']
    panel = exp.OUT/'offline.json'
    old = load(panel)
    plans = exp.OUT/'test-plan.json.gz'
    labels = exp.OUT/'test-labels.json.gz'
    if sha(labels)!=old['labels'] or sha(plans)!=load(exp.OUT/'freeze/config.json')['plan']:
        raise ValueError('changed decision panel')
    manifest(GRADE,dict(driver=sha(__file__),fit=sha(OUT/'config.json'),source=cfg['revision'],
        binaries={str(w):{n:sha(build_dir(w)/n) for n in BINARIES} for w in WIDTHS},
        helpers={n:sha(ROOT/n) for n in helpers},fixture=sha(ROOT/'research/results/sibling-pilot642/width-cost.json'),
        options=exp.prev.OPTIONS,depth=2,qdepth=2,phase='development',searched_plan=sha(plans),searched_labels=sha(labels),
        primary='exported sibling ordering',bootstrap_seed=BOOT,resamples=10000,reference_offline=sha(panel),
        compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],compiler_flags=FLAGS))


def integer_scores(path,w,ids):
    raw = path.read_bytes()
    rows = train.base.fit.FEATURES
    if raw[:18]!=b'CHUNN005'+struct.pack('<5H',1,w,rows,256,2048):
        raise ValueError('wrong signed layout or precision')
    matrix = np.frombuffer(raw,dtype='<i2',offset=18).reshape(rows+1,w)
    prior = train.base.read_net(train.control.trial.task.pilot.NET,16)
    if not np.array_equal(matrix[:-1,0],prior[:-1,0]) or matrix[-1,0]!=int(prior[-1,0])*16:
        raise ValueError('changed frozen material')
    head = matrix[-1].astype(np.int64)
    if np.abs(head[1:]).sum()>train.fine.RESIDUAL_BUDGET:
        raise ValueError('excess exported correction')
    cp = []
    for x in ids.reshape(-1,ids.shape[-1]):
        active = x[x!=0]
        acc = (matrix[np.abs(active)-1].astype(np.int32)*np.sign(active)[:,None]).sum(0)
        acc[0] = acc[0].clip(-32768,32768)
        acc[1:] = acc[1:].clip(-256,256)
        total = int(acc@head)*100
        cp.append(-int(np.sign(total))*min(24000,abs(total)//(256*2048)))
    return np.array(cp).reshape(ids.shape[:2])


def static_metrics(rows,cp,temperature):
    # Numerators and denominators are retained per source game for paired inference.
    groups = defaultdict(lambda:np.zeros(4))
    for r,scores in zip(rows,cp,strict=True):
        group = groups[r['seed']]
        ordinary = [(c,v) for c,v in zip(r['children'],scores,strict=True) if train.base.fit.ordinary(c)]
        for c,v in ordinary:
            group[2:] += [abs(1/(1+np.exp(-v/temperature))-c['labels']['256']['points']),1]
        for (c,v),(d,u) in combinations(ordinary,2):
            low,high = (c['labels'][k]['points']-d['labels'][k]['points'] for k in ('64','256'))
            if abs(low)>=.01 and high!=0:
                group[:2] += [(1+np.sign(high*(v-u)))/2,1]
    totals = np.stack(list(groups.values())).sum(0)
    if (len(groups),totals[1],totals[3])!=(204,463,1069):
        raise ValueError('unexpected validation population')
    return {str(k):v.tolist() for k,v in sorted(groups.items())}


def searched_panel(path):
    plans = exp.study.read_archive(exp.OUT/'test-plan.json.gz')
    labels = exp.study.read_archive(exp.OUT/'test-labels.json.gz')
    records = []
    with ExitStack() as stack:
        engine = ab_player(stack,str(path))
        for option in exp.prev.OPTIONS:
            key,value = option.split('=')
            engine.send(f'setoption name {key} value {value}')
        engine.ready()
        for row,graded in zip(plans,labels,strict=True):
            if row['id']!=graded['id']:
                raise ValueError('misaligned teacher panel')
            points,scored = [],[]
            for c,target in zip(row['children'],graded['children'],strict=True):
                if (c['move'],c['sfen'])!=(target['move'],target['sfen']):
                    raise ValueError('wrong panel child')
                label = target['labels']['1024']
                points.append(label['points'])
                if label['source']=='board_or_history':
                    scored.append(int(30000*(2*label['points']-1)))
                else:
                    engine.send('usinewgame')
                    engine.send('position startpos moves '+' '.join([*row['moves'],c['move']]))
                    value,_ = search(engine,2)
                    scored.append(-value)
            best = np.flatnonzero(np.array(scored)==max(scored))
            cost = max(points)-float(np.mean(np.array(points)[best]))
            records.append(dict(id=row['id'],seed=row['seed'],cp=scored,points=points,regret=cost))
    if len(records)!=141 or len({r['seed'] for r in records})!=72:
        raise ValueError('unexpected decision panel')
    return records


def grade_seed(w,s,rows,ids,cfg):
    tag = train.name(w,s)
    path = OUT/(tag+'.nnue')
    receipt = load(OUT/(tag+'.json'))
    identity = dict(model=sha(path),grading=sha(GRADE/'config.json'),fit_receipt=sha(OUT/(tag+'.json')))
    if receipt['sha256']!=identity['model'] or receipt['identity']['config']!=sha(OUT/'config.json'):
        raise ValueError('incompatible model '+tag)
    dest = GRADE/(tag+'.json')
    if dest.is_file():
        if load(dest)['identity']!=identity:
            raise ValueError('changed graded model '+tag)
        return
    os.chdir(build_dir(w))
    native = train.control.cpp_scores(path,rows)
    if not np.array_equal(native,integer_scores(path,w,ids)):
        raise ValueError('native/Python score mismatch '+tag)
    static_groups = static_metrics(rows,native,cfg['temperature_cp'])
    if w==16:
        groups = np.array(list(static_groups.values())).sum(0)
        old = load(train.control.OUT/'summary.json')['models'][str(s)]['2048']
        if abs(groups[0]/groups[1]-old['ordering'])>1e-12 or abs(groups[2]/groups[3]-old['teacher_mae'])>1e-12:
            raise ValueError('width-16 validation metrics differ from the archived run')
    subprocess.run([sys.executable,ROOT/'tests/ab_export_test.py',path],check=True)
    checked = subprocess.check_output(['./ab-tests',path],text=True).strip()
    if '38381 fixture moves round-tripped' not in checked:
        raise ValueError('incomplete native checks')
    panel = searched_panel(path)
    save(dest,dict(identity=identity,fixture_checks=checked,validation_parity=int(native.size),
                   validation_cp=native.tolist(),by_game=static_groups,panel=panel))
    print('Graded',tag,flush=True)


def measure_search():
    roots = load(ROOT/'research/results/sibling-pilot642/width-cost.json')['roots'][::3]
    timings = {w:[] for w in WIDTHS}
    signatures = {}
    for w in (16,256,1024,1024,256,16,256,16,1024,1024,16,256):
        path = OUT/(train.name(w,SEEDS[0])+'.nnue')
        cmd = [build_dir(w)/'ab-lab','bench','2','2','0',path,'1','0']
        result = subprocess.check_output(cmd,input='\n'.join(roots)+'\n',text=True)
        fields = [line.split('\t') for line in result.splitlines()]
        if len(fields)!=len(roots) or any(len(f)!=7 for f in fields):
            raise ValueError('incomplete benchmark')
        sig = [f[:5]+[f[-1]] for f in fields]
        if signatures.setdefault(w,sig)!=sig:
            raise ValueError('search varied between timing repetitions')
        timings[w].append(sum(int(f[5]) for f in fields))
    report = {}
    for w in WIDTHS:
        nodes = sum(int(f[2]) for f in signatures[w])
        report[str(w)] = dict(nodes=nodes,search_us=timings[w],nodes_per_second=nodes*1e6/statistics.median(timings[w]))
    return report


def paired(metric_games,seed):
    # Shape: widths x games x (numerator, denominator), averaged over fixed training seeds.
    a = np.array(metric_games)
    den = a[0,:,1]
    if not np.array_equal(a[:,:,1],np.broadcast_to(den,a[:,:,1].shape)):
        raise ValueError('unaligned game weights')
    point = a[:,:,0].sum(1)/den.sum()
    diff = a[1:,:,0]-a[0,:,0]
    estimates = point[1:]-point[0]
    rng = np.random.default_rng(seed)
    maxima = []
    for _ in range(100):
        indices = rng.integers(len(den),size=(100,len(den)))
        delta = diff[:,indices].sum(2)/den[indices].sum(1)
        maxima.extend(np.max(np.abs(delta-estimates[:,None]),axis=0))
    radius = np.quantile(maxima,.95)
    return dict(mean=dict(zip(map(str,WIDTHS),point.tolist())),delta_vs_16={str(w):dict(
        delta=d,simultaneous95=[d-radius,d+radius]) for w,d in zip(WIDTHS[1:],estimates)})


def summarize():
    metrics = {k:[] for k in ('ordering','teacher_mae','searched_regret')}
    per_fit = {}
    for w in WIDTHS:
        observations,panels = [],[]
        for s in SEEDS:
            tag = train.name(w,s)
            g = load(GRADE/(tag+'.json'))
            r = load(OUT/(tag+'.json'))
            ordered = sorted(g['by_game'],key=int)
            observations.append([g['by_game'][k] for k in ordered])
            game_costs = defaultdict(list)
            for row in g['panel']:
                game_costs[row['seed']].append(row['regret'])
            panels.append([[np.mean(game_costs[k]),1] for k in sorted(game_costs)])
            credit,n,err,k = np.sum(observations[-1],axis=0)
            per_fit[tag] = dict(ordering=credit/n,teacher_mae=err/k,searched_regret=np.mean(panels[-1],axis=0)[0],
                sha256=r['sha256'],nonzero=r['residual_nonzero'],changed_new_columns=r['new_columns_changed'],
                active_new_columns=r['new_columns_active'],fit_seconds=r['fit_seconds'],cpu_seconds=r['cpu_seconds'],
                bytes=r['bytes'],realized_cap_cp=r['realized_cap_cp'])
        mean = np.mean(observations,axis=0)
        metrics['ordering'].append(mean[:,:2])
        metrics['teacher_mae'].append(mean[:,2:])
        metrics['searched_regret'].append(np.mean(panels,axis=0))
    timing = measure_search()
    summary = dict(training=sha(OUT/'config.json'),grading=sha(GRADE/'config.json'),fits=per_fit,
        metrics={k:paired(v,BOOT) for k,v in metrics.items()},throughput_first_seed=timing,
        grade_receipts={train.name(w,s):sha(GRADE/(train.name(w,s)+'.json')) for w in WIDTHS for s in SEEDS})
    save(OUT/'summary.json',summary)
    print(summary['metrics'],flush=True)


def lane(seed):
    # One process per seed. Native helpers inherit the lane's affinity.
    cpu = (5,7,9)[SEEDS.index(seed)]
    with (RUN/f'grade-{seed}.log').open('a') as log:
        subprocess.run(['taskset','-c',str(cpu),sys.executable,'-u',str(Path(__file__).resolve()),'--worker',str(seed)],
                       cwd=ROOT,check=True,stdout=log,stderr=subprocess.STDOUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',type=int,choices=SEEDS,help=argparse.SUPPRESS)
    parser.add_argument('--build',action='store_true',help='only build the three native evaluators')
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.worker:
        cfg = load(OUT/'config.json')
        _,_,_,_,rows,ids = train.control.prepare()
        for w in WIDTHS:
            grade_seed(w,args.worker,rows,ids,cfg)
        return
    RUN.mkdir(exist_ok=True,parents=True)
    with (RUN/'grading.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for w in WIDTHS:
            build(w)
        if args.build:
            return
        freeze()
        with ThreadPoolExecutor(len(SEEDS)) as pool:
            list(pool.map(lane,SEEDS))
        if (OUT/'summary.json').exists():
            old = load(OUT/'summary.json')
            if old['grading']!=sha(GRADE/'config.json') or any(sha(GRADE/(k+'.json'))!=v for k,v in old['grade_receipts'].items()):
                raise ValueError('published summary inputs changed')
            print('Verified all completed grades.',flush=True)
        else:
            os.sched_setaffinity(0,[5])
            summarize()


if __name__=='__main__':
    main()
